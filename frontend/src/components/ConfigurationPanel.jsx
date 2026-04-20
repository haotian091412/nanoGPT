import React, { useState } from 'react';

function ConfigurationPanel({ config, onConfigChange, onGenerate, loading }) {
  const [seedsInput, setSeedsInput] = useState(config.seeds.join(', '));
  const [maxTokens, setMaxTokens] = useState(config.max_new_tokens);
  const [temperature, setTemperature] = useState(config.temperature);
  const [prompt, setPrompt] = useState(config.prompt);

  const handleSeedsChange = (e) => {
    const value = e.target.value;
    setSeedsInput(value);
    
    const seeds = value
      .split(',')
      .map(s => s.trim())
      .filter(s => s !== '')
      .map(s => parseInt(s, 10))
      .filter(n => !isNaN(n));
    
    onConfigChange({ seeds });
  };

  const handleMaxTokensChange = (e) => {
    const value = parseInt(e.target.value, 10);
    setMaxTokens(value);
    onConfigChange({ max_new_tokens: value });
  };

  const handleTemperatureChange = (e) => {
    const value = parseFloat(e.target.value);
    setTemperature(value);
    onConfigChange({ temperature: value });
  };

  const handlePromptChange = (e) => {
    const value = e.target.value;
    setPrompt(value);
    onConfigChange({ prompt: value });
  };

  const quickSeedsPresets = [
    { label: '3 个种子', seeds: [42, 1337, 2024] },
    { label: '5 个种子', seeds: [42, 1337, 2024, 8888, 9999] },
    { label: '7 个种子', seeds: [42, 1337, 2024, 8888, 9999, 12345, 98765] },
  ];

  const quickPrompts = [
    "To be, or not to be, that is the question:",
    "人工智能的未来发展趋势是",
    "Once upon a time in a galaxy far, far away",
    "The quick brown fox jumps over the lazy dog",
  ];

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
      <h2 className="text-xl font-semibold text-slate-800 mb-4">
        配置参数
      </h2>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-2">
              初始 Prompt
            </label>
            <textarea
              value={prompt}
              onChange={handlePromptChange}
              rows={3}
              className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 resize-none"
              placeholder="输入初始 prompt..."
            />
            <div className="mt-2 flex flex-wrap gap-2">
              {quickPrompts.map((p, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    setPrompt(p);
                    onConfigChange({ prompt: p });
                  }}
                  className="text-xs px-2 py-1 bg-slate-100 hover:bg-slate-200 text-slate-600 rounded transition-colors"
                >
                  {p.length > 25 ? p.substring(0, 25) + '...' : p}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-700 mb-2">
              随机种子 (用逗号分隔)
            </label>
            <input
              type="text"
              value={seedsInput}
              onChange={handleSeedsChange}
              className="w-full px-3 py-2 border border-slate-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500"
              placeholder="例如: 42, 1337, 2024"
            />
            <div className="mt-2 flex flex-wrap gap-2">
              {quickSeedsPresets.map((preset, idx) => (
                <button
                  key={idx}
                  onClick={() => {
                    const seedsStr = preset.seeds.join(', ');
                    setSeedsInput(seedsStr);
                    onConfigChange({ seeds: preset.seeds });
                  }}
                  className="text-xs px-3 py-1 bg-blue-100 hover:bg-blue-200 text-blue-700 rounded transition-colors"
                >
                  {preset.label}
                </button>
              ))}
            </div>
            <p className="mt-1 text-xs text-slate-500">
              当前已选择 {config.seeds.length} 个种子: {config.seeds.join(', ')}
            </p>
          </div>
        </div>

        <div className="space-y-6">
          <div>
            <label className="block text-sm font-medium text-slate-700 mb-2">
              生成 Token 数量: <span className="text-blue-600 font-semibold">{maxTokens}</span>
            </label>
            <input
              type="range"
              min="50"
              max="500"
              step="10"
              value={maxTokens}
              onChange={handleMaxTokensChange}
              className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
            />
            <div className="flex justify-between text-xs text-slate-500 mt-1">
              <span>50</span>
              <span>500</span>
            </div>
          </div>

          <div>
            <label className="block text-sm font-medium text-slate-700 mb-2">
              Temperature (随机性): <span className="text-blue-600 font-semibold">{temperature.toFixed(2)}</span>
            </label>
            <input
              type="range"
              min="0.1"
              max="2.0"
              step="0.1"
              value={temperature}
              onChange={handleTemperatureChange}
              className="w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-blue-600"
            />
            <div className="flex justify-between text-xs text-slate-500 mt-1">
              <span>更确定 (0.1)</span>
              <span>更随机 (2.0)</span>
            </div>
          </div>

          <div className="flex items-end">
            <button
              onClick={onGenerate}
              disabled={loading}
              className={`w-full py-3 px-6 rounded-lg font-medium transition-all ${
                loading
                  ? 'bg-slate-400 cursor-not-allowed text-white'
                  : 'bg-blue-600 hover:bg-blue-700 text-white shadow-lg hover:shadow-xl'
              }`}
            >
              {loading ? (
                <span className="flex items-center justify-center gap-2">
                  <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z" />
                  </svg>
                  生成中... (可能需要一些时间)
                </span>
              ) : (
                '开始对比测试'
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default ConfigurationPanel;
