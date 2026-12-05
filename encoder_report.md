n covers = 96

### worst-case recovery over QF 70-95 (%), subset = all  (* = in verification loop)
| channel | MQ-RAS | MQ-RAS-E | MQ-RAS-T | MQ-RAS-T6 |
|---|---|---|---|---|
| Pillow/IJG | 97.9* | 96.9* | 94.8* | 94.8* |
| mozjpeg MS-SSIM tbl | 0.0 | 11.5 | 95.8* | 95.8* |
| mozjpeg default (trellis) | 0.0 | 0.0* | 30.2* | 55.2* |
| libjpeg 6b | 97.9 | 96.9 | 94.8 | 94.8 |
| turbo float-DCT | 97.9 | 96.9 | 94.8 | 94.8 |
| IJG tbl + trellis | 13.5 | 19.8 | 78.1 | 90.6 |
| flat tbl | 97.9 | 97.9 | 96.9 | 96.9 |
| PSNR-HVS tbl | 0.0 | 28.1 | 96.9 | 96.9 |
| PSNR-HVS tbl + trellis | 0.0 | 0.0 | 44.8 | 53.1 |
| Klein tbl | 0.0 | 0.0 | 85.4 | 94.8 |
| Watson tbl | 0.0 | 0.0 | 4.2 | 0.0 |
| Watson tbl + trellis | 0.0 | 0.0 | 0.0 | 0.0 |
| Ahumada tbl | 99.0 | 99.0 | 99.0 | 99.0 |
| Peterson tbl | 97.9 | 97.9 | 96.9 | 96.9 |
| covers verified (sendable) % | 97.9 | 0.0 | 30.2 | 55.2 |
| mean RS parity bytes | 35.0 | 128.0 | 106.0 | 95.3 |
| mean coefficient changes | 342.3 | 567.8 | 525.5 | 557.4 |
| PSNR cover JPEG (dB) | 38.2 | 38.2 | 37.2 | 37.2 |
| PSNR stego (dB) | 35.9 | 34.8 | 34.6 | 34.0 |
| held-out worst | 0.0 | 0.0 | 0.0 | 0.0 |
| held-out mean | 67.2 | 73.3 | 87.5 | 87.9 |

### worst-case recovery over QF 70-95 (%), subset = verified_only  (* = in verification loop)
| channel | MQ-RAS | MQ-RAS-E | MQ-RAS-T | MQ-RAS-T6 |
|---|---|---|---|---|
| Pillow/IJG | 100.0* | — | 100.0* | 100.0* |
| mozjpeg MS-SSIM tbl | 0.0 | — | 100.0* | 100.0* |
| mozjpeg default (trellis) | 0.0 | — | 100.0* | 96.2* |
| libjpeg 6b | 100.0 | — | 100.0 | 100.0 |
| turbo float-DCT | 100.0 | — | 100.0 | 100.0 |
| IJG tbl + trellis | 13.8 | — | 100.0 | 98.1 |
| flat tbl | 98.9 | — | 100.0 | 100.0 |
| PSNR-HVS tbl | 0.0 | — | 100.0 | 100.0 |
| PSNR-HVS tbl + trellis | 0.0 | — | 86.2 | 64.2 |
| Klein tbl | 0.0 | — | 100.0 | 96.2 |
| Watson tbl | 0.0 | — | 0.0 | 0.0 |
| Watson tbl + trellis | 0.0 | — | 0.0 | 0.0 |
| Ahumada tbl | 100.0 | — | 100.0 | 100.0 |
| Peterson tbl | 98.9 | — | 100.0 | 100.0 |
| covers verified (sendable) % | 97.9 | 0.0 | 30.2 | 55.2 |
| mean RS parity bytes | 35.0 | 128.0 | 106.0 | 95.3 |
| mean coefficient changes | 342.3 | 567.8 | 525.5 | 557.4 |
| PSNR cover JPEG (dB) | 38.2 | 38.2 | 37.2 | 37.2 |
| PSNR stego (dB) | 35.9 | 34.8 | 34.6 | 34.0 |
| held-out worst | 0.0 | — | 0.0 | 0.0 |
| held-out mean | 67.4 | — | 90.4 | 89.2 |
