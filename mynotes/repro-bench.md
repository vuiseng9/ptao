
On B200x1

`make bench_quantize_f8f4`

M, K = 16384, block_size = 32

| mode                         |    time_us | mem_bw_gbps |
|------------------------------|-----------:|------------:|
| dim0_mxfp8_floor_no_compile  |   4211.904 |     193.189 |
| dim0_mxfp8_floor             |    124.928 |    6513.312 |
| dim0_mxfp8_rceil             |    124.960 |    6511.644 |
| dim0_mxfp8_triton_floor      |    139.264 |    5842.823 |
| dim0_mxfp4_floor             |    517.056 |    1314.127 |
| dim0_nvfp4                   |    853.008 |     806.400 |
| dim0_nvfp4_triton_swizzle    |    194.688 |    3533.170 |

#### Microbench, sweep EP
`make ubench_sweep_ep`

bf16 baseline improves as compared to the shared results, therefore lower in speedup. Number wise, mxfp8 also slightly better now.

```
M,N,K,G                  recipe                  bf16_fwd_bwd_us    scaled_fwd_bwd_us  scaled_fwd_bwd_speedup      bf16_fwd_us    scaled_fwd_us  scaled_fwd_speedup
-----------------------  --------------------  -----------------  -------------------  ------------------------  -------------  ---------------  --------------------
(16384, 8192, 5120, 1)   MoEScalingType.MXFP8           3169.42               2796.02  1.134x                         1080.3            729.344  1.481x
(16384, 8192, 5120, 2)   MoEScalingType.MXFP8           3374.69               2919.78  1.156x                          962.544          759.936  1.267x
(16384, 8192, 5120, 4)   MoEScalingType.MXFP8           3370.08               3034.21  1.111x                          889.056          811.472  1.096x
(16384, 8192, 5120, 8)   MoEScalingType.MXFP8           3339.44               3403.62  0.981x                          958.816          990.208  0.968x
(128000, 8192, 5120, 1)  MoEScalingType.MXFP8          29028.6               20751.8   1.399x                         9379.92          5725.15   1.638x
(128000, 8192, 5120, 2)  MoEScalingType.MXFP8          28764.4               20771.9   1.385x                         9195.1           5652.42   1.627x
(128000, 8192, 5120, 4)  MoEScalingType.MXFP8          29281.2               20803.5   1.408x                         8868.35          5634.99   1.574x
(128000, 8192, 5120, 8)  MoEScalingType.MXFP8          29241.3               21730.8   1.346x                         8952.88          5671.94   1.578x
(16384, 1536, 5120, 1)   MoEScalingType.MXFP8            734.208              2610.91  0.281x                          224.256          288.96   0.776x
(16384, 1536, 5120, 2)   MoEScalingType.MXFP8            735.776              2507.49  0.293x                          216              284.832  0.758x
(16384, 1536, 5120, 4)   MoEScalingType.MXFP8            738.736              2588.51  0.285x                          205.856          278.624  0.739x
(16384, 1536, 5120, 8)   MoEScalingType.MXFP8            715.744              2600.35  0.275x                          204.56           286.88   0.713x
(128000, 1536, 5120, 1)  MoEScalingType.MXFP8           5715.07               7155.81  0.799x                         1657.3           2020.58   0.82x
(128000, 1536, 5120, 2)  MoEScalingType.MXFP8           5643.28               6386.46  0.884x                         1607.84          1832      0.878x
(128000, 1536, 5120, 4)  MoEScalingType.MXFP8           5114.85               5677.86  0.901x                         1697.89          1654.69   1.026x
(128000, 1536, 5120, 8)  MoEScalingType.MXFP8           5576.22               5708.77  0.977x                         1684.58          1606.67   1.048x
(16384, 2048, 7168, 1)   MoEScalingType.MXFP8           1772.54               2743.82  0.646x                          354.112          413.488  0.856x
(16384, 2048, 7168, 2)   MoEScalingType.MXFP8           1380.35               2733.06  0.505x                          380.16           412.736  0.921x
(16384, 2048, 7168, 4)   MoEScalingType.MXFP8           1769.94               2745.34  0.645x                          381.024          434.432  0.877x
(16384, 2048, 7168, 8)   MoEScalingType.MXFP8           1245.02               2398.18  0.519x                          373.024          450.656  0.828x
(128000, 2048, 7168, 1)  MoEScalingType.MXFP8           9962.14              10103.6   0.986x                         3062.37          2947.6    1.039x
(128000, 2048, 7168, 2)  MoEScalingType.MXFP8          10100.7                9238.38  1.093x                         3223.04          2705.26   1.191x
(128000, 2048, 7168, 4)  MoEScalingType.MXFP8          10491.9                9351.28  1.122x                         3093.55          2692.13   1.149x
(128000, 2048, 7168, 8)  MoEScalingType.MXFP8           9709.49               9207.65  1.055x                         2972.21          2694.1    1.103x
```
#### Benchmark single moe layer fw+bw pass

`make bench_one_layer_llama4_17b_16e`
```
total_M: 131072, N: 8192, K: 5120
bf16 time: 175.935 ms
mxfp8 time: 135.750 ms
speedup: 1.296x
```

`make bench_one_layer_dsv3_671b_256e`
```
total_M: 131072, N: 2048, K: 7168
bf16 time: 65.040 ms
mxfp8 time: 58.787 ms
speedup: 1.106x
```


TODO: Single node benchmarks with 4xB200
End-to-end training benchmark with TorchTitan: Llama4 Scout vs bfloat16 baseline