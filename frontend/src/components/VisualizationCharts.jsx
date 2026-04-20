import React, { useMemo } from 'react';
import ReactECharts from 'echarts-for-react';

function VisualizationCharts({ results, pairwiseComparisons }) {
  const tokenCountChartOption = useMemo(() => {
    if (!results || results.length === 0) return null;

    const seeds = results.map(r => `Seed ${r.seed}`);
    const totalTokens = results.map(r => r.token_ids.length);
    const generatedTokens = results.map(r => r.generated_token_count);
    const promptTokens = results.map(r => r.prompt_token_count);

    return {
      title: {
        text: '各 Seed Token 数量对比',
        left: 'center',
        textStyle: { fontSize: 16, fontWeight: 'bold', color: '#334155' },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
      },
      legend: {
        data: ['Prompt Token', '生成 Token', '总 Token'],
        bottom: 0,
      },
      grid: {
        left: '3%',
        right: '4%',
        bottom: '15%',
        top: '15%',
        containLabel: true,
      },
      xAxis: {
        type: 'category',
        data: seeds,
        axisLabel: { rotate: 30 },
      },
      yAxis: {
        type: 'value',
        name: 'Token 数量',
      },
      series: [
        {
          name: 'Prompt Token',
          type: 'bar',
          stack: 'total',
          data: promptTokens,
          itemStyle: { color: '#94a3b8' },
        },
        {
          name: '生成 Token',
          type: 'bar',
          stack: 'total',
          data: generatedTokens,
          itemStyle: { color: '#3b82f6' },
        },
        {
          name: '总 Token',
          type: 'line',
          data: totalTokens,
          itemStyle: { color: '#ef4444' },
          lineStyle: { width: 2 },
        },
      ],
    };
  }, [results]);

  const similarityMatrixOption = useMemo(() => {
    if (!pairwiseComparisons || pairwiseComparisons.length === 0) return null;

    const uniqueSeeds = [];
    pairwiseComparisons.forEach(pc => {
      if (!uniqueSeeds.includes(pc.seed1)) uniqueSeeds.push(pc.seed1);
      if (!uniqueSeeds.includes(pc.seed2)) uniqueSeeds.push(pc.seed2);
    });
    uniqueSeeds.sort((a, b) => a - b);

    const n = uniqueSeeds.length;
    const seedIndex = {};
    uniqueSeeds.forEach((seed, idx) => seedIndex[seed] = idx);

    const data = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) {
          data.push([i, j, 1.0]);
        } else {
          const seed1 = uniqueSeeds[i];
          const seed2 = uniqueSeeds[j];
          const comparison = pairwiseComparisons.find(
            pc => (pc.seed1 === seed1 && pc.seed2 === seed2) || 
                  (pc.seed1 === seed2 && pc.seed2 === seed1)
          );
          if (comparison) {
            data.push([i, j, comparison.similarity]);
          } else {
            data.push([i, j, 0]);
          }
        }
      }
    }

    return {
      title: {
        text: '相似度矩阵热力图',
        left: 'center',
        textStyle: { fontSize: 16, fontWeight: 'bold', color: '#334155' },
      },
      tooltip: {
        position: 'top',
        formatter: (params) => {
          const seed1 = uniqueSeeds[params.data[0]];
          const seed2 = uniqueSeeds[params.data[1]];
          const similarity = (params.data[2] * 100).toFixed(2);
          return `Seed ${seed1} vs Seed ${seed2}<br/>相似度: ${similarity}%`;
        },
      },
      grid: {
        left: '15%',
        right: '10%',
        top: '20%',
        bottom: '15%',
      },
      xAxis: {
        type: 'category',
        data: uniqueSeeds.map(s => `Seed ${s}`),
        splitArea: { show: true },
        axisLabel: { rotate: 45 },
      },
      yAxis: {
        type: 'category',
        data: uniqueSeeds.map(s => `Seed ${s}`),
        splitArea: { show: true },
      },
      visualMap: {
        min: 0,
        max: 1,
        calculable: true,
        orient: 'horizontal',
        left: 'center',
        bottom: '0%',
        inRange: {
          color: ['#fee08b', '#fc8d59', '#d73027'],
        },
        text: ['高相似度', '低相似度'],
        textStyle: { color: '#64748b' },
      },
      series: [
        {
          name: '相似度',
          type: 'heatmap',
          data: data,
          label: {
            show: true,
            formatter: (params) => {
              return (params.data[2] * 100).toFixed(1) + '%';
            },
          },
          emphasis: {
            itemStyle: {
              shadowBlur: 10,
              shadowColor: 'rgba(0, 0, 0, 0.5)',
            },
          },
        },
      ],
    };
  }, [pairwiseComparisons]);

  const pairwiseComparisonOption = useMemo(() => {
    if (!pairwiseComparisons || pairwiseComparisons.length === 0) return null;

    const sortedComparisons = [...pairwiseComparisons].sort(
      (a, b) => a.similarity - b.similarity
    );

    return {
      title: {
        text: '两两对比详情',
        left: 'center',
        textStyle: { fontSize: 16, fontWeight: 'bold', color: '#334155' },
      },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params) => {
          const data = params[0];
          const comparison = sortedComparisons[data.dataIndex];
          return `
            Seed ${comparison.seed1} vs Seed ${comparison.seed2}<br/>
            相似度: ${(comparison.similarity * 100).toFixed(2)}%<br/>
            差异率: ${(comparison.diff_ratio * 100).toFixed(2)}%<br/>
            LCS 长度: ${comparison.lcs_length}
          `;
        },
      },
      legend: {
        data: ['相似度', '差异率'],
        bottom: 0,
      },
      grid: {
        left: '3%',
        right: '4%',
        bottom: '15%',
        top: '15%',
        containLabel: true,
      },
      xAxis: {
        type: 'category',
        data: sortedComparisons.map(pc => `${pc.seed1} vs ${pc.seed2}`),
        axisLabel: { rotate: 30, fontSize: 10 },
      },
      yAxis: {
        type: 'value',
        name: '比例',
        max: 1,
        axisLabel: {
          formatter: '{value}',
        },
      },
      series: [
        {
          name: '相似度',
          type: 'bar',
          data: sortedComparisons.map(pc => pc.similarity),
          itemStyle: { color: '#10b981' },
        },
        {
          name: '差异率',
          type: 'bar',
          data: sortedComparisons.map(pc => pc.diff_ratio),
          itemStyle: { color: '#f59e0b' },
        },
      ],
    };
  }, [pairwiseComparisons]);

  if (!results || results.length === 0) return null;

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
        <h2 className="text-xl font-semibold text-slate-800 mb-4">
          可视化分析
        </h2>
        
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {tokenCountChartOption && (
            <div className="bg-slate-50 rounded-lg p-4">
              <ReactECharts
                option={tokenCountChartOption}
                style={{ height: '350px', width: '100%' }}
                opts={{ renderer: 'canvas' }}
              />
            </div>
          )}

          {similarityMatrixOption && (
            <div className="bg-slate-50 rounded-lg p-4">
              <ReactECharts
                option={similarityMatrixOption}
                style={{ height: '350px', width: '100%' }}
                opts={{ renderer: 'canvas' }}
              />
            </div>
          )}
        </div>

        {pairwiseComparisonOption && (
          <div className="mt-6 bg-slate-50 rounded-lg p-4">
            <ReactECharts
              option={pairwiseComparisonOption}
              style={{ height: '350px', width: '100%' }}
              opts={{ renderer: 'canvas' }}
            />
          </div>
        )}
      </div>
    </div>
  );
}

export default VisualizationCharts;
