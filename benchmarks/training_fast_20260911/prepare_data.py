"""Recover omitted cells from the audited source, with coordinate/order checks."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from probe import DATA, BASE

torch.set_num_threads(1)
manifest = json.loads((DATA / 'manifest.json').read_text())
source = Path(manifest['source'])
audit = {}
for split in ('train', 'valid'):
    collect, offsets, metadata = torch.load(DATA / (split+'.pt'), weights_only=True)
    cells = []
    sources = []
    i = 0
    details = next(row for row in manifest['splits'] if row['split'] == split)['systems_detail']
    for detail in details:
        system = source / split / detail['name']
        symbols = (system / 'type_map.raw').read_text().split()
        from ase.data import atomic_numbers
        types = np.loadtxt(system / 'type.raw', dtype=int).reshape(-1)
        numbers = torch.tensor([atomic_numbers[symbols[t]] for t in types])
        count = 0
        for set_dir in sorted(system.glob('set.*')):
            positions = np.load(set_dir / 'coord.npy')
            box = np.load(set_dir / 'box.npy')
            real_types_path = set_dir / 'real_atom_types.npy'
            real_types = np.load(real_types_path) if real_types_path.exists() else None
            for path in (set_dir / 'coord.npy', set_dir / 'box.npy'):
                sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            for frame_index, (xyz, cell) in enumerate(zip(positions, box)):
                start, stop = offsets['coordinate'][i:i+2]
                torch.testing.assert_close(collect['coordinate'][start:stop], torch.tensor(xyz.reshape(-1,3), dtype=torch.float32), atol=0, rtol=0)
                ns, ne = offsets['atomic_number'][i:i+2]
                frame_numbers = numbers if real_types is None else torch.tensor([atomic_numbers[symbols[t]] for t in real_types[frame_index]])
                assert torch.equal(collect['atomic_number'][ns:ne], frame_numbers), (split, detail['name'], frame_index, i)
                assert abs(np.linalg.det(cell.reshape(3,3))) > 1e-10
                cells.append(cell.reshape(1,3,3))
                i += 1
                count += 1
        assert count == detail['frames']
    assert i == metadata['n_data']
    collect['cell'] = torch.tensor(np.concatenate(cells), dtype=torch.float32)
    offsets['cell'] = torch.arange(i+1)
    destination = BASE / (split+'_with_cells.pt')
    torch.save((collect, offsets, metadata), destination)
    audit[split] = dict(frames=i, original_sha256=hashlib.sha256((DATA/(split+'.pt')).read_bytes()).hexdigest(),
                        recovered_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), sources=sources,
                        coordinate_and_atom_order_exact=True)
(BASE/'cells_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
print({split:row['frames'] for split,row in audit.items()}, flush=True)
