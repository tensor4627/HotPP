"""Full FP64 mixed-structure long-range training gradient comparison."""
import copy
import json
import torch
from probe import setup, data_batch, fresh, objective, error, save, BASE, FunctionalTraining, PROPS
from batched_lr import BatchedLongRange
from hotpp.data.ptdata import PtData
from hotpp.training import training_layout

results = []
for method in ('ewald', 'pme'):
    model, _ = setup(torch.float64, method)
    dataset = PtData(str(BASE/'train_with_cells.pt'))
    batch = data_batch(4, dtype=torch.float64, dataset=dataset)
    expected, truth = objective(model, batch)
    expected.backward()
    expected_grads = {k:p.grad.clone() for k,p in model.named_parameters() if p.grad is not None}
    reference = copy.deepcopy(model)
    reference.zero_grad(set_to_none=True)
    variant = training_layout(reference)
    main = variant.models['main']
    main.lr_model = BatchedLongRange(main.lr_model)
    main.lr_model.prepare(batch)
    for functional in (False, True):
        reference.zero_grad(set_to_none=True)
        kernel = FunctionalTraining(variant) if functional else variant
        actual, prediction = objective(kernel, batch, functional)
        actual.backward()
        row = dict(method=method, functional=functional, loss=error(actual,expected),
            predictions={p:error(prediction[p+'_p'],truth[p+'_p']) for p in PROPS},
            gradients={k:error(p.grad, expected_grads[k]) for k,p in reference.named_parameters() if k in expected_grads})
        torch.testing.assert_close(actual,expected,atol=1e-9,rtol=1e-9)
        for k,p in reference.named_parameters():
            if k in expected_grads:
                torch.testing.assert_close(p.grad,expected_grads[k],atol=1e-8,rtol=1e-8)
        results.append(row)
        save('lr_cpu_validation.json',results)
        print(json.dumps({k:v for k,v in row.items() if k != 'gradients'}),flush=True)
