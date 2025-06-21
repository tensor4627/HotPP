//TODO: rewrite the cache timestep, use cache property?
// emag?

#include <mpi.h>
#include <stdlib.h>
#include <pair_spinmiao.h>
#include <string>
#include <numeric>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>
#include "atom.h"
#include "comm.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "memory.h"
#include "error.h"
#include "update.h"
#include "utils.h"

#include "fix_nve_spin.h"
#include "modify.h"


using namespace LAMMPS_NS;
using namespace std;


PairSPINMIAO::PairSPINMIAO(LAMMPS *lmp) : PairSpin(lmp) 
{
}


PairSPINMIAO::~PairSPINMIAO() 
{
    if (allocated) 
    {
        memory->destroy(setflag);
        memory->destroy(cutsq);
        memory->destroy(emag);
    }
    // delete the map from the global index to local index
    atom->map_delete();
    atom->map_style = Atom::MAP_NONE;
}


void PairSPINMIAO::allocate()
{
    int n = atom->ntypes;
    memory->create(setflag, n + 1, n + 1, "pair:setflag");
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= n; j++)
            setflag[i][j] = 1;
    memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
    allocated = 1;
}

void PairSPINMIAO::coeff(int narg, char** arg)
{
    if (!allocated)
        allocate();
}

void PairSPINMIAO::settings(int narg, char **arg)
{
    if (narg != 3)
        error->all(FLERR, "Illegal pair_style command");
    model_filename = arg[0];
    #if LAMMPS_VERSION_NUMBER >= 20200918
        cutoff = utils::numeric(FLERR, arg[1], false, lmp);
    #else
        cutoff = force->numeric(FLERR, arg[1]);
    #endif
    cutoffsq = cutoff * cutoff;
    model_prec = arg[2];
}


void PairSPINMIAO::init_style()
{
    if (!atom->sp_flag)
        error->all(FLERR,"Pair spin requires atom/spin style");

    // checking if nve/spin or neb/spin is a listed fix

    if ((comm->me == 0) && ((modify->get_fix_by_style("^nve/spin").size()
                            + modify->get_fix_by_style("^neb/spin").size()) == 0))
        error->warning(FLERR,"Using spin pair style without nve/spin or neb/spin");

    // use the new neighbor list starting from this version
    #if LAMMPS_VERSION_NUMBER >= 20220324
        neighbor->add_request(this, NeighConst::REQ_FULL);
    #else
        int irequest = neighbor->request(this, instance_me);
        neighbor->requests[irequest]->pair = 1;
        neighbor->requests[irequest]->half = 0;
        neighbor->requests[irequest]->full = 1;
    #endif
    int n = atom->ntypes;
    for (int i = 1; i <= n; i++)
        for (int j = 1; j <= n; j++)
            cutsq[i][j] = cutoffsq;
    try
    {
        //enable the optimize of torch.script
        torch::jit::GraphOptimizerEnabledGuard guard{true};
        torch::jit::setGraphExecutorOptimize(true);
        // load the model
        // Deserialize the ScriptModule from a file using torch::jit::load().
        module = torch::jit::load(model_filename);
        if (model_prec == "float") tensor_type = torch::kFloat32;
        // freeze the module
        int id;
        if (torch::cuda::is_available()) 
        {
            device = torch::kCUDA;
            cout << "The simulations are performed on the GPU" << endl;
            option1 = option1.pinned_memory(true);
            option2 = option2.pinned_memory(true);
            module.to(device);
        }
        module.eval();
        module = torch::jit::optimize_for_inference(module);
    }
    catch (const c10::Error& e) 
    {
        std::cerr << "error loading the model\n";
    }
    std::cout << "ok\n";

    // create the map from global to local
    if (atom->map_style == Atom::MAP_NONE) {
        atom->nghost = 0;
        atom->map_init(1);
        atom->map_set();
    }
    
    // get the lattice_flag from nve/spin

    auto fixes = modify->get_fix_by_style("^nve/spin");
    if (fixes.size() == 1)
        lattice_flag = (dynamic_cast<FixNVESpin *>(fixes.front()))->lattice_flag;
    else if (fixes.size() > 1)
        error->warning(FLERR,"Using multiple instances of fix nve/spin or neb/spin");

    // init. size of energy stacking lists
    nlocal_max = atom->nlocal;
    memory->grow(emag,nlocal_max,"pair/spin:emag");

}


double PairSPINMIAO::init_one(int i, int j) { return cutoff; }


void PairSPINMIAO::set_properties()
{
    properties = {"forces", "spin_torques"};
    if (eflag_global) properties.push_back("energy");
    if (eflag_atom) properties.push_back("site_energy");
    if (vflag_atom) error->all(FLERR, "Not support per-atom virial, please check vflag.");
    if (vflag_global) properties.push_back("virial");
    if (atom->sp_flag) properties.push_back("spin");   // Spin
}


void PairSPINMIAO::compute(int eflag, int vflag)
{
    #if LAMMPS_VERSION_NUMBER >= 20190329
        ev_init(eflag, vflag);
    #else
        if (eflag || vflag) ev_setup(eflag, vflag); 
        else evflag = vflag_fdotr = eflag_global = eflag_atom = 0;
    #endif
    set_properties();
    double **x = atom->x;
    double **f = atom->f;
    double **sp = atom->sp; // Spin
    double **fm = atom->fm; // Force on magnetic moment
    int *type = atom->type; 
    int nlocal = atom->nlocal, nghost = atom->nghost;
    int *ilist, *jlist, *numneigh, **firstneigh;
    int i, ii, inum, j, jj, jnum, maxneigh;
    int totneigh = 0, nall = nghost + nlocal;

    torch::Dict<std::string, torch::Tensor> batch_data;
    torch::Dict<std::string, torch::Tensor> results;

    inum = list->inum;
    ilist = list->ilist;
    numneigh = list->numneigh;
    firstneigh = list->firstneigh;
    int numneigh_atom = accumulate(numneigh, numneigh + inum , 0);

    std::vector<double> cart(inum * 3);
    std::vector<double> spin(inum * 3);                // Spin
    std::vector<long> idx_i(numneigh_atom);            // atom i
    std::vector<long> idx_j(numneigh_atom);            // atom j
    std::vector<double> offset(numneigh_atom * 3);      // offset
    std::vector<long> local_species(inum);
    std::vector<long> batch(inum);
    double dx, dy, dz, d2;
    if (nlocal_max < nlocal) {                    // grow emag lists if necessary
        nlocal_max = nlocal;
        memory->grow(emag,nlocal_max,"pair/spin:emag");
    }
    for (ii = 0; ii < inum; ++ii)
    {
        i = ilist[ii];
        emag[i] = 0.0; // Per-atom magnetic energy all set to 0.0
        // all atoms belong to the same batch
        batch[i] = 0;
        // element
        local_species[i] = type[i] - 1;
        // assign the cartesian coordinates
        cart[3 * i] = x[i][0];
        cart[3 * i + 1] = x[i][1];
        cart[3 * i + 2] = x[i][2];
        // assign the spin with sp
        spin[3 * i] = sp[i][0] * sp[i][3];
        spin[3 * i + 1] = sp[i][1] * sp[i][3];
        spin[3 * i + 2] = sp[i][2] * sp[i][3];
        // idx_i and idx_j
        for (jj = 0; jj < numneigh[i]; ++jj)
        {
            j = firstneigh[i][jj];
            dx = x[j][0] - x[i][0];
            dy = x[j][1] - x[i][1];
            dz = x[j][2] - x[i][2];
            d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < cutoffsq)
            {
                int j_local = atom->map(atom->tag[j]);
                idx_i[totneigh] = i;
                idx_j[totneigh] = j_local;
                offset[3 * totneigh] = x[j][0] - x[j_local][0];
                offset[3 * totneigh + 1] = x[j][1] - x[j_local][1];
                offset[3 * totneigh + 2] = x[j][2] - x[j_local][2];
                ++totneigh;
            }
        }
    }

    // test
    
    ofstream spin_file("spin.txt", ios::app);
    for (ii = 0; ii < inum; ++ii){
        spin_file << spin[ii*3] <<" " << spin[ii*3+1] <<" "<< spin[ii*3+2] <<" " << "\n";
    }
    spin_file.close();
    // ofstream cart_file("cart.txt", ios::app);
    // for (ii = 0; ii < nall * 3; ++ii){
    //     cart_file << cart[ii] << "\n";
    // }
    // cart_file.close();
    
    // ofstream batch_file("batch.txt", ios::app);
    // for (ii = 0; ii < inum; ++ii){
    //     batch_file << batch[ii] << " ";
    // }
    // batch_file.close();

    // ofstream atom_file("atom_index.txt", ios::app);
    // for (ii = 0; ii < totneigh * 2; ++ii){
    //     atom_file << atom_index[ii] << " ";
    // }
    // atom_file.close();

    // ofstream offset_file("offset.txt", ios::app);
    // for (ii = 0; ii < totneigh; ++ii){
    //     offset_file << idx_i[ii] << " "  << idx_j[ii] << " " 
    //     << offset[ii * 3] << " " << offset[ii * 3 + 1] << " " << offset[ii * 3 + 2] << "\n";
    // }
    // offset_file.close();

    // ofstream species_file("species.txt", ios::app);
    // for (ii = 0; ii < inum; ++ii){
    //     species_file << local_species[ii] << " ";
    // }
    // species_file.close();
    
    auto cart_ = torch::from_blob(cart.data(), {inum, 3}, option1).to(device, true).to(tensor_type);
    auto spin_ = torch::from_blob(spin.data(), {inum, 3}, option1).to(device, true).to(tensor_type);
    auto idx_i_ = torch::from_blob(idx_i.data(), {totneigh}, option2).to(device, true);
    auto idx_j_ = torch::from_blob(idx_j.data(), {totneigh}, option2).to(device, true);
    auto offset_ = torch::from_blob(offset.data(), {totneigh, 3}, option1).to(device, true).to(tensor_type);
    auto local_species_ = torch::from_blob(local_species.data(), {inum}, option2).to(device, true);
    auto batch_ = torch::from_blob(batch.data(), {inum}, option2).to(device, true);
    batch_data.insert("coordinate", cart_);
    batch_data.insert("atomic_number", local_species_);
    batch_data.insert("idx_i", idx_i_);
    batch_data.insert("idx_j", idx_j_);
    batch_data.insert("batch", batch_);
    batch_data.insert("offset", offset_);
    batch_data.insert("n_dim", torch::tensor(3, option2).to(device, true));
    batch_data.insert("n_batch", torch::tensor(1, option2).to(device, true));
    batch_data.insert("spin", spin_);  // Spin

    torch::IValue output = module.forward({batch_data, properties, false});
    results = c10::impl::toTypedDict<std::string, torch::Tensor>(output.toGenericDict());

    auto forces_tensor = results.at("forces_p").to(torch::kDouble).cpu().reshape({-1});
    auto forces = forces_tensor.data_ptr<double>();
    auto torques_tensor = results.at("spin_torques_p").to(torch::kDouble).cpu().reshape({-1});
    auto torques = torques_tensor.data_ptr<double>();
    // forces and torques
    cached_torques.resize(inum * 3);
    for (ii = 0; ii < inum; ++ii)
    {
        i = ilist[ii];
        for (j = 0; j < 3; ++j)
        {
            f[i][j] = forces[i*3+j];
            cached_torques[i*3+j] = torques[i*3+j];
            if (i == 1) std::cout << "???" << update->ntimestep << "pytorch calc!!! " << atom->sp[i][0] << " " << atom->sp[i][1] << " " << atom->sp[i][2] << " " 
        << atom->sp[i][3] << " " << cached_torques[i*3] << " " << cached_torques[i*3+1] << " " << cached_torques[i*3+2] << std::endl;
        }
    }
    ofstream torque_file("torque.txt", ios::app);
    for (ii = 0; ii < inum; ++ii){
        torque_file << cached_torques[ii*3] <<" " << cached_torques[ii*3+1] <<" "<< cached_torques[ii*3+2] <<" " << "\n";
    }
    torque_file.close();

    if (eflag_global)
    {
        auto energy_tensor = results.at("energy_p").to(torch::kDouble).cpu();
        auto energy = energy_tensor.data_ptr<double>();
        ev_tally(0, 0, nlocal, 1, energy[0], 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    if (eflag_atom)
    {
        auto site_energy_tensor = results.at("site_energy_p").to(torch::kDouble).cpu();
        auto site_energy = site_energy_tensor.data_ptr<double>();
        for (ii = 0; ii < nlocal; ++ii)
        {
            i = ilist[ii];
            eatom[i] = site_energy[i];
            emag[i] = 0.0; // Per-atom magnetic energy all set to 0.0
        }
    }
    if (vflag_global)
    {
        auto virial_tensor = results.at("virial_p").to(torch::kDouble).cpu().reshape({-1});
        auto virial_data = virial_tensor.data_ptr<double>();
        virial[0] = virial_data[0];
        virial[1] = virial_data[4];
        virial[2] = virial_data[8];
        virial[3] = (virial_data[1] + virial_data[3]) / 2;
        virial[4] = (virial_data[2] + virial_data[6]) / 2;
        virial[5] = (virial_data[5] + virial_data[7]) / 2;
    }

    if (vflag_fdotr) virial_fdotr_compute();

    cached_step = update->ntimestep;
}


void PairSPINMIAO::compute_single_pair(int ii, double fmi[3])
{
    if (ii == 1) std::cout << ii << "Compute single pair" << std::endl; 
    if (cached_step != update->ntimestep)
    {
        // if the cached step is not equal to the current step, we need to recompute the forces
        compute(update->eflag_global, update->vflag_global);
    }
    fmi[0] += cached_torques[ii*3];
    fmi[1] += cached_torques[ii*3+1];
    fmi[2] += cached_torques[ii*3+2];
    if (ii == 1) std::cout << ii << " " << atom->sp[ii][0] << " " << atom->sp[ii][1] << " " << atom->sp[ii][2] << " " 
    << atom->sp[ii][3] << " " 
        << cached_torques[ii*3] << " " << cached_torques[ii*3+1] << " " << cached_torques[ii*3+2] << std::endl;
    return;
}