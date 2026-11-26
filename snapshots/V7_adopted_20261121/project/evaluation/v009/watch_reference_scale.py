import watch
watch.JOBS=[(f'{stage}_v009_s{seed}','real') for stage,seeds in [('strict_growth_2500',(17,41)),('strict_standard',(17,29,41,53,67))] for seed in seeds]
watch.main('reference_scale.lock','reference_scale.json',capacity=1)
