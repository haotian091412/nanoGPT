import React from 'react';

function StatsOverview({ stats }) {
  if (!stats) return null;

  const statsCards = [
    {
      label: '平均相似度',
      value: (stats.average_similarity * 100).toFixed(2) + '%',
      description: '所有种子对之间的平均 SequenceMatcher 相似度',
      color: 'bg-emerald-50 border-emerald-200',
      textColor: 'text-emerald-700',
      icon: (
        <svg className="w-8 h-8 text-emerald-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
      ),
    },
    {
      label: '平均差异率',
      value: (stats.average_diff_ratio * 100).toFixed(2) + '%',
      description: '所有种子对之间的平均差异比例',
      color: 'bg-rose-50 border-rose-200',
      textColor: 'text-rose-700',
      icon: (
        <svg className="w-8 h-8 text-rose-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
        </svg>
      ),
    },
    {
      label: '平均 LCS 长度',
      value: stats.average_lcs_length.toFixed(1),
      description: '最长公共子序列的平均长度',
      color: 'bg-blue-50 border-blue-200',
      textColor: 'text-blue-700',
      icon: (
        <svg className="w-8 h-8 text-blue-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 7h12m0 0l-4-4m4 4l-4 4m0 6H4m0 0l4 4m-4-4l4-4" />
        </svg>
      ),
    },
    {
      label: '测试种子数量',
      value: stats.number_of_seeds,
      description: `生成 Token 范围: ${stats.min_tokens_generated} - ${stats.max_tokens_generated}`,
      color: 'bg-slate-50 border-slate-200',
      textColor: 'text-slate-700',
      icon: (
        <svg className="w-8 h-8 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10" />
        </svg>
      ),
    },
  ];

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
      <h2 className="text-xl font-semibold text-slate-800 mb-4">
        整体统计概览
      </h2>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {statsCards.map((card, idx) => (
          <div
            key={idx}
            className={`p-5 rounded-lg border ${card.color} transition-all hover:shadow-md`}
          >
            <div className="flex items-start justify-between">
              <div className="flex-1">
                <p className="text-sm text-slate-600 mb-1">{card.label}</p>
                <p className={`text-2xl font-bold ${card.textColor}`}>
                  {card.value}
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  {card.description}
                </p>
              </div>
              <div className="ml-3">{card.icon}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default StatsOverview;
