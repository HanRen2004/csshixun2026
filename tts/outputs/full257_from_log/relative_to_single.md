| model | method | pass@1 ? vs single | passed_tests ? vs single | candidate multiplier | token multiplier |
|---|---:|---:|---:|---:|---:|
| qwen2.5_05b_code_full_sft | repair | +0.0117 | +9 | 1.89x | 2.94x |
| qwen2.5_05b_code_full_sft | adaptive | +0.0272 | +25 | 3.53x | 5.97x |
| qwen2.5_05b_code_full_sft | star_cg | +0.0428 | +37 | 3.54x | 7.12x |
| qwen2.5_05b_code_full_sft | star_cg_no_template | +0.0117 | +15 | 3.60x | 7.24x |
| qwen2.5_05b_code_lora_dpo_merged | repair | +0.0117 | +9 | 1.97x | 2.14x |
| qwen2.5_05b_code_lora_dpo_merged | adaptive | +0.0195 | +18 | 3.92x | 4.35x |
| qwen2.5_05b_code_lora_dpo_merged | star_cg | +0.0389 | +34 | 3.86x | 3.71x |
