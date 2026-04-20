import React, { useState } from 'react';
import ConfigurationPanel from './components/ConfigurationPanel';
import ResultsDisplay from './components/ResultsDisplay';
import StatsOverview from './components/StatsOverview';
import VisualizationCharts from './components/VisualizationCharts';
import { generateWithSeeds } from './services/api';

function App() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [results, setResults] = useState(null);
  const [config, setConfig] = useState({
    prompt: "To be, or not to be, that is the question:",
    seeds: [42, 1337, 2024, 8888, 9999],
    max_new_tokens: 150,
    temperature: 0.8,
    top_k: 200,
  });

  const handleGenerate = async () => {
    setLoading(true);
    setError(null);
    
    try {
      const data = await generateWithSeeds(config);
      setResults(data);
    } catch (err) {
      setError(err.message || '生成失败，请检查后端服务是否启动');
    } finally {
      setLoading(false);
    }
  };

  const handleConfigChange = (newConfig) => {
    setConfig(prev => ({ ...prev, ...newConfig }));
  };

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="bg-white shadow-sm border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 py-6">
          <h1 className="text-3xl font-bold text-slate-800">
            GPT-2 随机种子对比可视化
          </h1>
          <p className="mt-2 text-slate-600">
            探索不同随机种子下文本生成结果的差异
          </p>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
        <ConfigurationPanel
          config={config}
          onConfigChange={handleConfigChange}
          onGenerate={handleGenerate}
          loading={loading}
        />

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-4">
            <p className="text-red-700">错误: {error}</p>
          </div>
        )}

        {results && (
          <>
            <StatsOverview stats={results.overall_stats} />
            <VisualizationCharts 
              results={results.results}
              pairwiseComparisons={results.pairwise_comparisons}
            />
            <ResultsDisplay 
              results={results.results}
              commonTokenIds={results.common_token_ids}
              promptTokenCount={results.prompt_token_count}
              pairwiseComparisons={results.pairwise_comparisons}
            />
          </>
        )}
      </main>
    </div>
  );
}

export default App;
