import streamlit as st
from docx import Document
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
import re
import pandas as pd

rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False

INDICATORS = ['教育水平', '专业对口度', '公司实力', '职业稳定性',
              '晋升速度', '重大成果', '领导力', '年龄合理性', '情商沟通']

AHP = np.array([0.144, 0.079, 0.144, 0.046, 0.079, 0.239, 0.144, 0.046, 0.079])

INDUSTRY_KW = {
    '电商': ['电商', '电子商务', '淘宝', '天猫', '京东', '拼多多', '直播', '带货', '运营', '网店'],
    '品牌': ['品牌', '营销', '广告', '公关', '传播', '策划', '市场', '推广'],
    '人力资源': ['人力资源', 'HR', '招聘', '培训', '绩效', '薪酬', '员工', '人才'],
    '生产': ['生产', '制造', '工厂', '车间', '质量', '工艺', '供应链', '设备', '精益'],
    '销售': ['销售', '客户', '业绩', '订单', '渠道', '商务', '拓展'],
    '研发': ['研发', '技术', '开发', '算法', '架构', '专利', '论文', '科研', '编程'],
}


def read_docx(file):
    doc = Document(file)
    return '\n'.join(p.text for p in doc.paragraphs if p.text.strip())


def auto_score(text):
    s = [0.5] * 9
    edu = 0.3
    if re.search(r'博士|PhD', text):
        edu = 0.9
    elif re.search(r'硕士|MBA|研究生', text):
        edu = 0.7
    elif re.search(r'本科|学士', text):
        edu = 0.5
    elif re.search(r'大专|专科', text):
        edu = 0.3
    if re.search(r'985|211|清华|北大|复旦|浙大|交大', text):
        edu = min(1, edu + 0.1)
    if re.search(r'注册|证书|PMP|CFA', text):
        edu = min(1, edu + 0.05)
    s[0] = round(edu, 3)
    s[1] = 0.5
    if re.search(r'阿里|腾讯|字节|华为|百度|微软|谷歌|苹果|IBM', text):
        s[2] = 1.0
    elif re.search(r'股份|上市|集团|控股|500强', text):
        s[2] = 0.7
    elif re.search(r'有限公司', text):
        s[2] = 0.4
    else:
        s[2] = 0.1
    years = [int(y) for y in re.findall(r'\d{4}', text) if 1980 < int(y) < 2030]
    if len(years) >= 2:
        span = max(years) - min(years)
        jobs = len(re.findall(r'\d{4}\s*[年/-]\s*\d{1,2}', text)) or 1
        s[3] = round(min(1, span / jobs / 5), 3)
    if re.search(r'总监|VP|副总裁|总经理', text):
        s[4] = 0.8
    elif re.search(r'经理', text):
        s[4] = 0.5
    elif re.search(r'主管', text):
        s[4] = 0.3
    else:
        s[4] = 0.2
    if '亿' in text:
        s[5] = 0.9
    elif re.search(r'千万|百万', text):
        s[5] = 0.7
    elif re.search(r'专利|奖|第一|突破', text):
        s[5] = 0.7
    elif re.search(r'负责|主导|牵头', text):
        s[5] = 0.5
    else:
        s[5] = 0.3
    lead = 0.3
    if re.search(r'总监|VP|副总裁|总经理', text):
        lead += 0.3
    elif re.search(r'经理', text):
        lead += 0.2
    elif re.search(r'主管', text):
        lead += 0.1
    tm = re.search(r'(\d+)\s*[人余号]', text)
    if tm:
        n = int(tm.group(1))
        lead += 0.3 if n >= 50 else 0.2 if n >= 10 else 0.1
    s[6] = round(min(1, lead), 3)
    birth = re.search(r'(19\d{2})', text)
    if birth:
        age = 2024 - int(birth.group(1))
        if 28 <= age <= 45:
            s[7] = 0.8
        elif 25 <= age <= 50:
            s[7] = 0.5
        else:
            s[7] = 0.3
    eq = 0.3
    if re.search(r'跨部门|协调|统筹', text):
        eq += 0.2
    if re.search(r'客户|沟通|对接', text):
        eq += 0.2
    if re.search(r'团队|管理|带领', text):
        eq += 0.15
    if re.search(r'解决|推动|落地', text):
        eq += 0.15
    s[8] = round(min(1, eq), 3)
    return s


def calc_match(text, industry):
    kws = INDUSTRY_KW.get(industry, [industry])
    hit = sum(1 for kw in kws if kw in text)
    if hit >= 3:
        return 1.0
    if hit >= 2:
        return 0.7
    if hit >= 1:
        return 0.5
    return 0.2


def entropy_weight(data):
    n, m = data.shape
    k = 1 / np.log(n)
    e = np.zeros(m)
    for j in range(m):
        col = data[:, j]
        s = col.sum()
        if s == 0:
            e[j] = 0
            continue
        p = col / s
        p = p[p > 0]
        e[j] = -k * (p * np.log(p)).sum()
    d = 1 - e
    return d / d.sum()


def game_weight(w1, w2):
    a11 = np.dot(w1, w1)
    a12 = np.dot(w1, w2)
    a22 = np.dot(w2, w2)
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-10:
        return (w1 + w2) / 2
    a1 = (a11 * a22 - a12 * a22) / det
    a2 = (a22 * a11 - a12 * a11) / det
    s = a1 + a2
    a1 /= s
    a2 /= s
    return a1 * w1 + a2 * w2


def topsis(data, w):
    V = data * w
    Vp = V.max(axis=0)
    Vm = V.min(axis=0)
    Dp = np.sqrt(((V - Vp) ** 2).sum(axis=1))
    Dm = np.sqrt(((V - Vm) ** 2).sum(axis=1))
    return Dm / (Dp + Dm)


import plotly.graph_objects as go

def draw_radar(scores, name):
    fig = go.Figure(data=go.Scatterpolar(
        r=scores.tolist() + [scores[0]],
        theta=INDICATORS + [INDICATORS[0]],
        fill='toself',
        line_color='#3498DB',
        fillcolor='rgba(52, 152, 219, 0.25)',
        line_width=2
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(range=[0, 1], tickfont_size=10),
            angularaxis=dict(tickfont_size=11)
        ),
        title=f'{name} 能力画像',
        title_x=0.5,
        title_font_size=16,
        showlegend=False,
        width=600,
        height=600
    )
    return fig


st.set_page_config(page_title='人才简历智能筛选系统', layout='wide')
st.title('📋 人才简历智能筛选系统')
st.caption('基于AHP-熵权法组合赋权与TOPSIS法的人才评价模型')

with st.sidebar:
    st.header('参数设置')
    uploaded_files = st.file_uploader('上传简历（可多选）', type=['docx'], accept_multiple_files=True)
    industry = st.selectbox('目标行业', list(INDUSTRY_KW.keys()) + ['其他（自定义）'])
    if industry == '其他（自定义）':
        industry = st.text_input('请输入行业名称', value='')
    st.subheader('权重调节')
    weights_input = []
    for i, ind_name in enumerate(INDICATORS):
        w = st.slider(ind_name, 0.0, 1.0, float(AHP[i]), 0.01)
        weights_input.append(w)
    w_sum = sum(weights_input)
    if w_sum > 0:
        user_weights = np.array([w / w_sum for w in weights_input])
    else:
        user_weights = AHP
    st.caption(f'权重和：{w_sum:.3f}（系统自动归一化）')
    if st.button('恢复默认权重'):
        st.rerun()

if uploaded_files and industry:
    candidates = []
    for f in uploaded_files:
        text = read_docx(f)
        scores = auto_score(text)
        scores[1] = calc_match(text, industry)
        name = f.name.replace('.docx', '')
        candidates.append({'name': name, 'scores': scores})
    data = np.array([c['scores'] for c in candidates])
    w_ent = entropy_weight(data)
    w = game_weight(user_weights, w_ent)
    final_scores = topsis(data, w)
    ranked = sorted(
        [{'name': c['name'], 'scores': c['scores'], 'total': final_scores[i]}
         for i, c in enumerate(candidates)],
        key=lambda x: -x['total']
    )
    st.subheader(f'📊 排名结果（{industry}行业，共{len(ranked)}份简历）')
    df = pd.DataFrame([
        {
            '排名': i + 1,
            '姓名': c['name'],
            '综合得分': round(c['total'], 3),
            **{INDICATORS[j]: round(c['scores'][j], 2) for j in range(9)}
        }
        for i, c in enumerate(ranked)
    ])
    st.dataframe(df, use_container_width=True, hide_index=True)
    weight_str = ' | '.join([f'{INDICATORS[i]} {w[i]:.3f}' for i in range(9)])
    st.caption(f'组合权重：{weight_str}')
    st.caption('（用户主观权重 + 熵权法客观权重，博弈论组合）')
    st.subheader('🎯 能力雷达图')
    names = [c['name'] for c in ranked]
    selected_name = st.selectbox('选择候选人查看雷达图', names)
    idx = names.index(selected_name)
        fig = draw_radar(np.array(ranked[idx]['scores']), selected_name)
    st.plotly_chart(fig, use_container_width=True)
  
else:
    st.info('👈 请在左侧上传简历并选择行业')
