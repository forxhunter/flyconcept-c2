import csv
from design import ARMS,SCREEN,EXTRA
names='''因果 Transformer
最近 16 位多层感知机
固定滞后向量拼接
历史前缀均值
多尺度滑动平均
扩张残差时序卷积
双层 GRU
双层 LSTM
128 位逻辑回归
二阶因子分解机
径向基网络
Elman 循环网络
固定随机循环储备池
普通因果卷积
门控扩张卷积
深度可分离时序卷积
并行多尺度卷积
多尺度 Haar 差分
截断指数平滑
游程与最长连续长度
二状态转移概率
滞后自相关
六位跨间距相似度
累积和变化检测
历史前缀方差
历史前缀最大值
学习加权前缀池化
核线性注意力
软类别累计频率
分块 GRU
分块因果注意力
卷积加 GRU'''.splitlines()
rows={l.split()[1]:int(l.split()[2]) for l in open('grid_gpu.log') if l.startswith('PASS ') and '_shift_' in l or l.startswith('PASS ') and '_center_' in l}
assert list(rows)==list(ARMS)
keys=list(dict.fromkeys('free' if a.startswith('mask') else a.split('_')[0] for a in ARMS))
assert len(keys)==len(names)==32
with open('matrix.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['method_id','method','arm','parameters','proposal','position','counter_fraction','loss','training','true_end','control','round0_steps','paired_seeds'])
    for a in ARMS:
        b,s,c=a.split('_')
        j=keys.index('free' if b=='mask' else b)
        w.writerow([j+1,names[j],a,rows[a],'mask' if b=='mask' else 'free',s,0 if c=='original' else .5,
                    c if c in ('rank','top4','protect','prefix','window') else 'max',
                    c if c in ('curriculum','burst','cosine') else 'default',int(c=='window'),
                    b+'_'+s+'_counter' if a in EXTRA else (b+'_'+s+'_original' if c=='counter' else ''),4096,8])
with open('round0.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['lane','seed','slot','arm','steps','batch_pairs'])
    for lane in range(8):
        for j in range(len(ARMS)):w.writerow([lane,41200+lane,j,ARMS[(lane+j)%len(ARMS)],4096,32])
