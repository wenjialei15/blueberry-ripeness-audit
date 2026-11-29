'use strict';

const byId = id => document.getElementById(id);
const text = (tag, value) => Object.assign(document.createElement(tag), { textContent: value });
const pp = value => value === null ? '无估算' : `${value.toFixed(1)} 个百分点`;
const pct = value => value === null ? '无估算' : `${(value * 100).toFixed(1)}%`;
const card = (label, value) => {
  const node = document.createElement('div');
  node.className = 'card';
  node.append(text('strong', value), text('span', label));
  return node;
};

function showResults(study) {
  const { train, calibration, test, source_check: external } = study.split;
  const baseline = study.summary.color;
  const model = study.summary.context;
  byId('split').textContent = `${study.source_images} 张公开田间照片 · 训练 ${train.images} · 校准 ${calibration.images} · 主测试 ${test.images} · 另来源 ${external.images}`;
  byId('headline').append(card('颜色基线 · 比例 MAE', pp(baseline.mae_pp)), card('颜色与纹理 · 比例 MAE', pp(model.mae_pp)), card('候选框可覆盖的真值比例', pct(study.proposal_oracle_recall)));
  model.groups.forEach((group, index) => {
    const missing = group.total - group.matched;
    const label = document.createElement('div');
    label.className = 'bar-title';
    label.append(text('span', index === 0 ? '全可见果实' : '部分遮挡果实'), text('strong', `${missing} / ${group.total} 漏检`));
    const bar = document.createElement('progress');
    bar.max = group.total;
    bar.value = missing;
    bar.setAttribute('aria-label', label.textContent);
    byId('bars').append(label, bar);
  });
  const retained = study.after_review;
  byId('review').append(text('p', retained ? `转人工复核 ${model.images - retained.images} / ${model.images} 张。保留照片的比例 MAE 为 ${pp(retained.mae_pp)}，全部可估算照片的比例 MAE 为 ${pp(model.mae_pp)}。` : '当前阈值下，测试照片全部转人工复核。'));
  const paired = study.paired;
  byId('paired').textContent = paired ? `同图配对比较 ${paired.pairs} 张。颜色与纹理相对颜色基线的 MAE 差值为 ${pp(paired.delta_pp)}，描述性 95% 重抽样区间为 [${paired.low.toFixed(1)}, ${paired.high.toFixed(1)}] 个百分点。` : '共同可评分照片不足，无法计算配对差值区间。';
  byId('external').textContent = `补充诊断中，给定人工标注框后的颜色分类比例 MAE 为 ${pp(study.supplied_boxes_color_mae_pp)}。另来源 ${external.images} 张的完整检测比例 MAE 为 ${pp(study.source_check.context.mae_pp)}。`;
}

function showCases(study) {
  const container = byId('cases');
  if (!study.cases.length) { container.hidden = true; return; }
  const selector = byId('photo');
  for (const [index, item] of study.cases.entries()) {
    const label = ['误差较小', '误差最大', '复核分数最高'][index];
    selector.append(Object.assign(text('option', `${label} · ${item.id}`), { value: item.id }));
  }
  let frame = 0;
  function draw() {
    const token = ++frame;
    const record = study.cases.find(item => item.id === selector.value);
    const score = study.images.find(item => item.id === selector.value);
    const mode = document.querySelector('[name="overlay"]:checked').value;
    const image = new Image();
    byId('case-info').textContent = `标注成熟比例 ${pct(score.context.reference)}，模型估计 ${pct(score.context.prediction)}。${score.review ? '建议人工复核。' : '按已校准阈值保留。'}`;
    byId('legend').textContent = mode === 'plain' ? '' : `紫色为成熟，浅黄为未成熟。${mode === 'truth' ? '虚线为部分遮挡标注。' : ''}`;
    image.onload = () => {
      if (token !== frame) return;
      const canvas = byId('photo-canvas');
      canvas.width = record.width; canvas.height = record.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(image, 0, 0);
      if (mode === 'plain') return;
      const boxes = mode === 'truth' ? record.truth_boxes : record.predicted_boxes;
      ctx.lineWidth = 2.2;
      for (const [left, top, right, bottom, label] of boxes) {
        const ripe = mode === 'truth' ? label >= 2 : label === 1;
        ctx.strokeStyle = ripe ? '#c8aaff' : '#fff19b';
        ctx.setLineDash(mode === 'truth' && label % 2 ? [4, 3] : []);
        ctx.strokeRect(left, top, right - left, bottom - top);
      }
    };
    image.src = record.file;
  }
  selector.addEventListener('change', draw);
  for (const input of document.querySelectorAll('[name="overlay"]')) input.addEventListener('change', draw);
  draw();
}

try {
  showResults(STUDY_DATA);
  showCases(STUDY_DATA);
  byId('report').hidden = false;
  byId('status').hidden = true;
} catch (error) {
  byId('status').textContent = '报告加载失败。请保留网页目录的完整文件后重新打开。';
  console.error(error);
}
