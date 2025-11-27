compatibality torchao and torch

https://github.com/pytorch/ao/issues/2919

| torchao version       | torch version            | torch version, torchao's Python API only |
|-----------------------|--------------------------|------------------------------------------|
| 0.15.0dev (nightly)   | 2.10.0dev (nightly)      | 2.10.0, 2.9.0, 2.8.0                     |
| 0.14.1                | 2.9.0                    | 2.9.0, 2.8.0, 2.7.1                      |
| 0.13.0                | 2.8.0                    | 2.8.0, 2.7.1, 2.6.0                      |
| 0.12.0                | 2.7.1, 2.6.0, 2.5.0      | n/a                                      |

Nov 26, ao=0.14.1, torch=2.9.0, captured in makefile

FBGEMM support matrix
https://docs.pytorch.org/FBGEMM/general/Releases.html#

MoE with low precision
https://github.com/pytorch/ao/tree/main/torchao/prototype/moe_training

Llama4 Scout
64 node GB200 cluster, 64*4, 256 GPUs, for 3K steps, sl8192
EP=16, FSDP

Autograd - ed
_to_mxfp8_then_scaled_grouped_mm = _MXFP8GroupedMM.apply

Dense MX
https://github.com/pytorch/ao/tree/main/torchao/prototype/mx_formats#mx-training

Dense F8
https://github.com/pytorch/ao/tree/main/torchao/float8


