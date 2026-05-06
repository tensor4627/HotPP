#ifndef LAMMPS_VERSION_NUMBER
#error Please define LAMMPS_VERSION_NUMBER to yyyymmdd
#endif

#ifdef PAIR_CLASS

PairStyle(spin/miao, PairSPINMIAO)

#else

#ifndef LMP_PAIR_SPINMIAO_H
#define LMP_PAIR_SPINMIAO_H

#include "pair_spin.h"
#include <torch/torch.h>
#include <torch/script.h>
#include <string>

namespace LAMMPS_NS 
{
    class PairSPINMIAO : public PairSpin
    {
        public:
            torch::jit::script::Module module;
            PairSPINMIAO(class LAMMPS *);
            virtual ~PairSPINMIAO();
            virtual void compute(int, int);
            virtual void compute_single_pair(int, double *);
            virtual void init_style();
            virtual double init_one(int, int);
            virtual void settings(int, char **);
            virtual void coeff(int, char **);
        protected:
            std::vector<std::string> properties{"forces", "spin_torques"};
            virtual void allocate();
            virtual void set_properties();
            int cached_step = -1; // to cache the step for compute_single_pair
            double cutoff;
            double cutoffsq;
            std::vector<double> cached_torques;
            std::string model_filename;
            std::string model_prec;
            torch::Dtype tensor_type=torch::kDouble;
            torch::TensorOptions option1=torch::TensorOptions().dtype(torch::kDouble);
            torch::TensorOptions option2=torch::TensorOptions().dtype(torch::kLong);
            torch::DeviceType device=torch::kCPU;
    };
}

#endif
#endif
