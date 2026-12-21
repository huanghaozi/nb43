from pathlib import Path
import torch,numpy as np,torch.nn.functional as F,sys,math,json,time
import argparse
p=argparse.ArgumentParser(description="Generate independent synthetic traces from the transient T32 GGUF on a desktop GPU.")
p.add_argument("model",type=Path,help="Transient T32 Q4_0 container, before panel packing")
p.add_argument("tokenizer",type=Path,help="Nanbeige4.3 tokenizer.json")
p.add_argument("output",type=Path,help="New directory for the 14 training batches")
sets=p.add_mutually_exclusive_group()
sets.add_argument("--audit",action="store_true",help="128 additional questions for evaluation only")
sets.add_argument("--expand",action="store_true",help="Produce the separate 48 short-response training shards")
opt=p.parse_args()
import gguf
from tokenizers import Tokenizer
torch.set_grad_enabled(False);torch.set_num_threads(6)
d=opt.output
d.mkdir(parents=True,exist_ok=False)
tok=Tokenizer.from_file(str(opt.tokenizer))
print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info(),flush=True)
assert torch.cuda.mem_get_info()[0]>9500*1024**2
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def response(s):return enc('<|im_start|>'+s)[1:]
w={t.name:t for t in gguf.GGUFReader(str(opt.model)).tensors}
def weight(name,idx=None):
    v=w[name+'.weight'];x=v.data if idx is None else v.data[idx]
    if v.tensor_type.name=='F32':return torch.from_numpy(x.copy()).cuda()
    assert v.tensor_type.name=='Q4_0',v.tensor_type
    val=torch.empty((len(x),int(v.shape[0])),device='cuda',dtype=torch.float16)
    for i in range(0,len(x),2048):
        r=torch.from_numpy(x[i:i+2048].copy()).cuda().view(-1,18)
        sc=r[:,:2].contiguous().view(torch.float16)
        a=torch.cat((r[:,2:] & 15,r[:,2:] >>4),1).half()
        val[i:i+2048]=a.sub_(8).mul_(sc).view(-1,val.shape[1])
    return val
emb=weight("token_embd");head=weight("output"); normw=weight("output_norm")
wt=[{s:weight(f'blk.{j}.'+s) for s in ('attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down','attn_norm','ffn_norm')} for j in range(22)]
def norm(x,w):return F.rms_norm(x,(3072,),w,eps=1e-5)
def q8(x):
    z=x.reshape(-1,32);a=z.abs().amax(1,True)/127.
    return ((z/a.clamp_min(1e-20)).round().half()*a.half()).view(x.shape)

import random
torch.manual_seed(42)
rng=random.Random(4242)
# A fixed bank of new generic topics. No test prompts, responses or document sources.
topics="""竹林 红树林 萤火虫 风筝 纸灯笼 花岗岩 石灰岩 沙丘 郁金香 企鹅 木棉树 雾凇 茶园 珊瑚礁 羊毛 黄豆 季风 河流 三角洲 候鸟 墨水 松鼠 云雾 椰子树 纤维 鲸鱼 种子 冰川 闪电 彩虹
点字图书 博物馆 剧院 交响乐 水彩画 盲文 立体声 口琴 戏曲 青花瓷 竹编 油画 木工 插画 版画 唱片 皮影 木偶剧 散文 诗歌 乐器 书法 织布 油纸伞 陶器 壁画 相声 篆刻 花灯
直流电机 二维码 货运列车 滑轮组 显微镜 二胡 自行车 折叠伞 风力发电机 投影仪 测距仪 温度计 望远镜 空气压缩机 潜水艇 地铁 风扇 铅笔 拱桥 无人机 复印机 传统磨坊 黑白相机 热气球 日晷 玻璃瓶 轮船 闹钟 农用水泵
单元测试 版本控制 散列表 堆排序 操作系统 字符编码 搜索引擎 图像压缩 编程语言 关系数据库 栈结构 二叉树 视频编码 文档检索 文本编辑器 矢量图 函数式编程 统计图 图论 方差 概率论 蒙特卡洛模拟 小数 长方体 圆周率 矩阵运算 逻辑推理 抛物线 分数 百分比
定向越野 写日记 时间管理 长跑 跳绳 羽毛球 乒乓球 蛙泳 骑行 水培蔬菜 种花 养鱼 盆景 划船 徒步 放风筝 烘焙 制作面包 果酱 豆浆 围棋 象棋 摄影 露营 乐高积木 团队合作 读书 小组讨论 演讲 速写
雨水回收 城市绿化 乡村旅游 垃圾分类 旧书交换 节能照明 社区服务 公园设计 远程办公 仓库管理 城市规划 合唱比赛 陶艺展览 校园义卖 运动会 共享工具 城市交通 自助取票 公共自行车 观鸟活动 停车场设计 生态保护 校园广播 旅行计划 语音识别 农业灌溉 科普活动 笔记整理""".split()
forms=['给新手讲讲{}，包括常见的误解。','以{}为例写一篇科普小文章。','介绍{}的三个特点，分别解释。','说说你对{}的理解，举几个生活中的例子。','给一个初学者列一份学习{}的提纲。','请设计一个关于{}的课堂活动。','写一段关于{}的对话，包含一问一答。','请用通俗的语言解释{}，并总结要点。','用表格梳理{}的常见问题和说明。','从历史沿革、现状和发展趋势三个方面介绍{}。','围绕{}写一个故事，注意细节。','围绕{}设计五个问题，给出解释。','用一段中文描述{}，然后翻译为英文。','请分点说明{}的原理和用途，最后给出总结。']
prompts=[f.format(t) for t in topics for f in rng.sample(forms,3)]
rng.shuffle(prompts)
def prompt(s):return enc('<|im_start|>user\n'+s+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')

# Fresh instructions and disjoint topics for the final validation split.
more="""资料归档 社团招募 会议纪要 新闻报道 淡水湖泊 运动场 云计算 降雨量 树木年轮 电脑显示器 固体废物 潮汐能 葡萄栽培 酒店前台 客运站 校园读书会 斑马线 纸箱包装 手写字体 影院 公交乘车卡 鞋柜 家用音箱 夏令营 美术课 小动物救助 旅行相册 法语发音
科学实验 交通信号灯 面包店 钟表店 电池回收 家庭菜园 豌豆 植物园 假期计划 传统节日 化石展览 竞赛规则 录音棚 桌游 公开演讲 城市噪音 卧室布置 咖啡店 码头 牧场 管道运输 天然橡胶 衣物收纳 摄像机 动画制作 校园体育节 实验器材 博物馆讲解
小组合作 词频统计 纸质包装 食堂排队 装配线 文件命名 品牌设计 铁路货运 财务报表 现场参观 用户调研 分布式缓存 货架布置 库存盘点 应用开发 设计评审 液晶显示器 标签打印 原料采购 文件格式 资料检索 供货计划 列表排序 零件管理 统计分析 调试程序 订单跟踪 计时器 退换货流程 过程验收 产品研发 项目总结""".split()
forms2=['用分点的方式解释{}中容易出现的三类问题和改进措施。','以{}为主题写一封给同事的邮件，控制在150字。','给{}写个一页纸的计划，包含负责人、时间和检查点。','假设你在主持一次讨论{}的会议，整理会议记录。','针对{}写一段问答，格式为Q和A。','{}的优缺点有哪些？以清晰的表格呈现。','整理{}的操作步骤，尽量简洁。','在{}的场景里设计一道数学题并写出计算过程。','请以{}为主题，列出关键概念，附上英文术语。','制定一份{}的入门笔记，提供两个例子。','写一个有趣的关于{}的谜语，解释谜底。','用一小段Python示例表示{}的有关数据。','围绕{}，以科普编辑的口吻回复读者来信。','我想了解{}，请解释相关常识。','给我五条有关{}的常见建议，编号列举。','帮我起草一个关于{}的简短通知。']
moretrain=[f.format(t) for t in more for f in rng.sample(forms2,6)]
moretrain += ['用Python完成下面的任务，给出代码和思路。'+t for t in ['合并有序列表','判断质数','翻转链表','统计一段文字中每个字符出现的次数','寻找最大公约数','输出杨辉三角','生成随机整数','求两个集合的交集','用循环求阶乘','分组并计算平均值','实现二分查找','实现队列','实现归并排序','读取CSV文件','从文件名提取后缀']]
rng.shuffle(moretrain)
heldout=['请把{}讲给中学生听，给出三个例子。'.format(t) for t in '帆船 蝴蝶 直升机 灯塔 雨衣 城堡 豆腐 悬索桥 橡皮擦 蜜蜂 迷宫 班车 录像机 海岸线 登山包 沙漏 天鹅 蘑菇 奶酪 明信片 昆虫标本 路牌 榕树 手机屏幕 打字机 花坛 溪流 玉米 稻田 耳机 文件夹 邮筒'.split()]
heldout+=['写一份关于{}的小组讨论记录，写清决议。'.format(t) for t in '公共花园 校报 无线耳麦 服装设计 地图导航 采访活动 停车位 体操比赛 黑板报 物流配送 数字展厅 自动售票机 档案馆 随身听 太极拳 茶具 漫画展 英语角 走廊照明 记者站 教室管理 饮用水供应 标签分类 城市绿道 志愿团队 文具盒 邮件客户端 电子游戏 盆栽展 销售记录 商场电梯 兼职招聘'.split()]
assert len(heldout)==64 and len(moretrain)>=448
prompts=prompts[:384]+moretrain[:448]+heldout

B=64;L=96
if opt.expand:
    from curriculum import additional
    prompts=additional(moretrain[448:])
    L=48
elif opt.audit:
    from curriculum import audit
    prompts=audit()
    L=48
def generation(group,idx):
    MAX=196
    ids=torch.zeros((B,MAX),device='cuda',dtype=torch.long)
    pref=list(map(prompt,group))
    n=torch.tensor(list(map(len,pref)),device='cuda')
    low=min(map(len,pref));high=max(map(len,pref))
    stop=high+L-1
    assert stop<MAX
    for j,seq in enumerate(pref):ids[j,:len(seq)]=torch.tensor(seq,device='cuda')
    cache=torch.empty((44,2,B,8,MAX,128),dtype=torch.float16,device='cuda')
    phase=torch.arange(MAX,device='cuda',dtype=torch.float32).view(1,1,MAX,1)*(120000000.0**(-torch.arange(64,device='cuda',dtype=torch.float32)/64))
    co,si=phase.cos(),phase.sin()
    features=[];full=[];outs=[];soft=[];marks=[]
    start=time.time()
    for t in range(low-1,stop):
        a=0 if t==low-1 else t
        end=t+1
        x=emb[ids[:,a:end]].float()
        def rot(val):
            z=val.view(B,end-a,-1,128).transpose(1,2).float()
            u,v=z[...,0::2],z[...,1::2];c=co[:,:,a:end];s=si[:,:,a:end]
            return torch.stack((u*c-v*s,u*s+v*c),dim=-1).flatten(3).half()
        for loop in range(2):
            for j,o in enumerate(wt):
                h=q8(norm(x,o['attn_norm']))
                q=rot(F.linear(h,o['attn_q']))
                k,v=cache[22*loop+j].unbind(0)
                k[:,:,a:end]=rot(F.linear(h,o['attn_k']))
                v[:,:,a:end]=F.linear(h,o['attn_v']).view(B,end-a,8,128).transpose(1,2)
                if a==0:
                    att=F.scaled_dot_product_attention(q,k[:,:,:end].repeat_interleave(6,1),v[:,:,:end].repeat_interleave(6,1),is_causal=True)
                else:
                    q=q.reshape(B*8,6,128)
                    sc=torch.bmm(q,k[:,:,:end].reshape(B*8,end,128).transpose(1,2))*(128**-.5)
                    att=torch.bmm(sc.softmax(-1),v[:,:,:end].reshape(B*8,end,128)).view(B,48,1,128)
                x=x+F.linear(q8(att.transpose(1,2).reshape(B,end-a,-1).float()),o['attn_output']).float()
                h=q8(norm(x,o['ffn_norm']))
                act=F.silu(F.linear(h,o['ffn_gate']).float())*F.linear(h,o['ffn_up']).float()
                x=x+F.linear(q8(act),o['ffn_down']).float()
            x=norm(x,normw)
            (features if loop==0 else full).append(x[:,-1].half())
        logits=F.linear(q8(x[:,-1]),head).float()
        back=ids[:,max(0,t+1-64):t+1]
        histmask=torch.arange(max(0,t+1-64),t+1,device='cuda')[None,:]>=n[:,None]
        ix=torch.where(histmask,back,torch.full_like(back,logits.shape[1]-1))
        vals=logits.gather(1,ix)
        logits.scatter_(1,ix,torch.where(vals>0,vals/1.05,vals*1.05))
        z,i=logits.topk(16,dim=-1)
        ids[:,end]=torch.where(n>end,ids[:,end],i[:,0])
        outs.append(i.int());soft.append(z.half());marks.append(ids[:,t].clone())
    arrays=[torch.stack(x,1).cpu() for x in (features,full,outs,soft,marks)]
    r=[]
    for i,seq in enumerate(pref):
        prefix=len(seq)-low
        yy=arrays[2][i,prefix:prefix+L,0].tolist()
        length=next((u for u,tokid in enumerate(yy) if tokid>=166100),L)
        if length>6:
            r.append(tuple(y[i,prefix:prefix+length].clone() for y in arrays))
    torch.save(r,d/f'synth23-{idx}.pt')
    print('batch',idx,'examples',len(r),'positions',sum(len(row[0]) for row in r),'wall',round(time.time()-start,2),'mem',torch.cuda.max_memory_allocated()//1024**2,flush=True)
print('loaded',len(prompts),torch.cuda.mem_get_info(),flush=True)
for i in range(len(prompts)//B):
    generation(prompts[B*i:B*(i+1)],i)
