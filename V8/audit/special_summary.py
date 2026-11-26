"""Render the same-site simulations and source-preservation checks in the V8 report."""
def build(panel,cert):
    methods=panel['studies']['position_only']
    extra=['','### 同时区分型号泛化和误差规律泛化','',
           '以下使用 86 个安装，在相同工位采支持与查询。支持记录只有位置测量，六档支持数合并统计。分别固定型号与未知误差场，便于单独看出另一因素的影响。','',
           '| 机械臂型号 | 未知位置误差的生成规律 | 四来源单轴达标率 | 总位置三维 RMS（mm） |','|---|---|---:|---:|']
    for role,name in [('test','参与过训练的型号，新安装'),('heldout_model','整个型号留出')]:
        for variant,label in [('nominal','原规律'),('spectral','替换为谱函数')]:
            r=next(z for z in methods if z['role']==role and z['budget']=='all' and z['method']=='V8候选' and z['variant']==variant)
            extra.append(f"| {name} | {label} | {r['pooled_hit']:.2%} | {r['observed_total_pos_vector_rms']:.5f} |")
    ext=next(z for z in panel['external_m800']['position_only'] if z['role']=='all' and z['budget']=='all' and z['method']=='V8候选' and z['variant']=='nominal')
    extra+=['',f"另测训练目录外的六轴 FANUC M-800/60-20B，6 个安装、仅有位置测量、六档支持合并时，四来源单轴达标率为 {ext['pooled_hit']:.2%}，总位置三维 RMS 为 {ext['observed_total_pos_vector_rms']:.5f} mm。主测试表合并了不同输入完整度，两个表的百分比应分别解读。",'',
            '### 直接几何分支对各来源的影响','',
            '| 局部参考变化 | 实际改变的查询次数 | 出现退化的来源、坐标轴条件数 |','|---|---:|---:|']
    c=cert['panels']['challenges']['conditions']
    for k,label in [('world_cmd','世界参考只改变理论位置'),('world_common','世界参考同时改变理论与实测'),('link_cmd','内部连接力臂只改变理论位置'),('link_common','内部连接力臂同时改变理论与实测')]:
        r=c[k]
        extra.append(f"| {label} | {r.get('changed',0):,} | {r.get('bad',0):,} |")
    extra+=['','在同一组新权重下逐安装、支持抽样、输入可见性、预算、来源和轴与关闭几何分支的结果比较。命中数、绝对残差和、平方残差和任一指标变差即记一次。此处观察到的退化出现在未知位置来源。安装平移、有效关节零偏、负载响应和所有姿态来源逐元素相同。各条结果见 studies/SUPPLEMENTAL_AUDIT.md、studies/source_regressions.csv 和 challenges/ACTIVE_EXAMPLES.json。','']
    return extra

