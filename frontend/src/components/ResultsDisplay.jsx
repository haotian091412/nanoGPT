import React, { useState, useMemo } from 'react';

function TokenDisplay({ token, isPrompt, isCommon, index }) {
  const displayToken = token === ' ' ? '\u00A0' : token;
  
  let bgColor = 'bg-white';
  let borderColor = 'border-slate-200';
  let textColor = 'text-slate-800';
  
  if (isPrompt) {
    bgColor = 'bg-slate-100';
    borderColor = 'border-slate-300';
    textColor = 'text-slate-600';
  } else if (!isCommon) {
    bgColor = 'bg-amber-50';
    borderColor = 'border-amber-300';
    textColor = 'text-amber-800';
  }
  
  return (
    <span
      className={`inline-flex items-center px-1 py-0.5 m-0.5 rounded text-sm font-mono border ${bgColor} ${borderColor} ${textColor} transition-colors hover:opacity-80`}
      title={`Token ${index}: ${JSON.stringify(token)}${isPrompt ? ' (Prompt)' : ''}${!isCommon && !isPrompt ? ' (不同)' : ''}`}
    >
      {displayToken}
    </span>
  );
}

function ResultColumn({ result, promptTokenCount, commonTokenSet, isActive, onClick }) {
  const generatedOnlyTokens = result.tokens.slice(promptTokenCount);
  const commonInGenerated = generatedOnlyTokens.filter(t => commonTokenSet.has(t)).length;
  
  const uniquePercentage = generatedOnlyTokens.length > 0 
    ? ((generatedOnlyTokens.length - commonInGenerated) / generatedOnlyTokens.length * 100).toFixed(1)
    : 0;

  return (
    <div
      onClick={onClick}
      className={`flex-1 min-w-0 cursor-pointer transition-all rounded-lg border ${
        isActive 
          ? 'ring-2 ring-blue-500 border-blue-500 shadow-lg' 
          : 'border-slate-200 hover:border-slate-300 hover:shadow-md'
      }`}
    >
      <div className={`px-4 py-3 rounded-t-lg ${isActive ? 'bg-blue-50' : 'bg-slate-50'} border-b border-slate-200`}>
        <div className="flex items-center justify-between">
          <h3 className="font-semibold text-slate-800">
            Seed: <span className="text-blue-600">{result.seed}</span>
          </h3>
          <div className="flex items-center gap-2 text-xs">
            <span className="px-2 py-1 bg-slate-100 text-slate-600 rounded">
              {result.generated_token_count} tokens
            </span>
            <span className={`px-2 py-1 rounded ${
              parseFloat(uniquePercentage) > 30 
                ? 'bg-amber-100 text-amber-700' 
                : 'bg-emerald-100 text-emerald-700'
            }`}>
              {uniquePercentage}% 唯一
            </span>
          </div>
        </div>
      </div>
      
      <div className="p-4 bg-white rounded-b-lg max-h-96 overflow-y-auto">
        <div className="mb-3">
          <p className="text-xs text-slate-500 mb-1 font-medium">Prompt:</p>
          <div className="flex flex-wrap">
            {result.tokens.slice(0, promptTokenCount).map((token, idx) => (
              <TokenDisplay
                key={`prompt-${idx}`}
                token={token}
                isPrompt={true}
                isCommon={true}
                index={idx}
              />
            ))}
          </div>
        </div>
        
        <div className="border-t border-slate-100 pt-3">
          <p className="text-xs text-slate-500 mb-1 font-medium">生成内容:</p>
          <div className="flex flex-wrap">
            {generatedOnlyTokens.map((token, idx) => {
              const globalIdx = promptTokenCount + idx;
              return (
                <TokenDisplay
                  key={`gen-${idx}`}
                  token={token}
                  isPrompt={false}
                  isCommon={commonTokenSet.has(token)}
                  index={globalIdx}
                />
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}

function DetailedComparison({ results, pairwiseComparisons, selectedSeeds, promptTokenCount }) {
  const [referenceSeed, setReferenceSeed] = useState(selectedSeeds[0] || null);
  
  const comparison = useMemo(() => {
    if (!referenceSeed || !pairwiseComparisons) return null;
    
    const comps = pairwiseComparisons.filter(
      pc => pc.seed1 === referenceSeed || pc.seed2 === referenceSeed
    );
    
    return comps.map(pc => {
      const otherSeed = pc.seed1 === referenceSeed ? pc.seed2 : pc.seed1;
      return {
        ...pc,
        otherSeed,
        isSeed1First: pc.seed1 === referenceSeed,
      };
    }).sort((a, b) => a.otherSeed - b.otherSeed);
  }, [referenceSeed, pairwiseComparisons]);

  if (!comparison || comparison.length === 0) return null;

  const referenceResult = results.find(r => r.seed === referenceSeed);

  return (
    <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
      <h3 className="text-lg font-semibold text-slate-800 mb-4">
        详细对比 - 选择参考 Seed
      </h3>
      
      <div className="flex flex-wrap gap-2 mb-6">
        {selectedSeeds.map(seed => (
          <button
            key={seed}
            onClick={() => setReferenceSeed(seed)}
            className={`px-4 py-2 rounded-lg font-medium transition-all ${
              seed === referenceSeed
                ? 'bg-blue-600 text-white shadow-md'
                : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
            }`}
          >
            Seed {seed}
          </button>
        ))}
      </div>

      <div className="space-y-4">
        {comparison.map((comp, idx) => {
          const otherResult = results.find(r => r.seed === comp.otherSeed);
          
          return (
            <div key={idx} className="border border-slate-200 rounded-lg overflow-hidden">
              <div className="bg-slate-50 px-4 py-3 border-b border-slate-200">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-slate-800">
                    Seed {referenceSeed} ↔ Seed {comp.otherSeed}
                  </span>
                  <div className="flex items-center gap-4 text-sm">
                    <span className="text-emerald-600">
                      相似度: <strong>{(comp.similarity * 100).toFixed(2)}%</strong>
                    </span>
                    <span className="text-amber-600">
                      差异率: <strong>{(comp.diff_ratio * 100).toFixed(2)}%</strong>
                    </span>
                    <span className="text-blue-600">
                      LCS: <strong>{comp.lcs_length}</strong> tokens
                    </span>
                  </div>
                </div>
              </div>
              
              <div className="p-4 grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <p className="text-sm font-medium text-slate-700 mb-2">
                    Seed {referenceSeed} (参考) - 生成的 Token
                  </p>
                  <div className="flex flex-wrap p-3 bg-slate-50 rounded-lg max-h-48 overflow-y-auto">
                    {referenceResult && referenceResult.tokens.slice(promptTokenCount).map((token, i) => (
                      <TokenDisplay
                        key={i}
                        token={token}
                        isPrompt={false}
                        isCommon={comp.lcs_tokens.includes(token)}
                        index={i}
                      />
                    ))}
                  </div>
                </div>
                
                <div>
                  <p className="text-sm font-medium text-slate-700 mb-2">
                    Seed {comp.otherSeed} - 生成的 Token
                  </p>
                  <div className="flex flex-wrap p-3 bg-slate-50 rounded-lg max-h-48 overflow-y-auto">
                    {otherResult && otherResult.tokens.slice(promptTokenCount).map((token, i) => (
                      <TokenDisplay
                        key={i}
                        token={token}
                        isPrompt={false}
                        isCommon={comp.lcs_tokens.includes(token)}
                        index={i}
                      />
                    ))}
                  </div>
                </div>
              </div>

              {comp.lcs_tokens.length > 0 && (
                <div className="px-4 pb-4">
                  <p className="text-sm font-medium text-slate-700 mb-2">
                    最长公共子序列 (LCS) - 共 {comp.lcs_tokens.length} 个 token
                  </p>
                  <div className="flex flex-wrap p-3 bg-emerald-50 border border-emerald-200 rounded-lg">
                    {comp.lcs_tokens.map((token, i) => (
                      <span
                        key={i}
                        className="inline-flex items-center px-1 py-0.5 m-0.5 rounded text-sm font-mono bg-emerald-100 border border-emerald-300 text-emerald-800"
                        title={`LCS Token ${i}: ${JSON.stringify(token)}`}
                      >
                        {token === ' ' ? '\u00A0' : token}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ResultsDisplay({ results, promptTokens, promptTokenCount, pairwiseComparisons }) {
  const [activeSeed, setActiveSeed] = useState(null);
  const [viewMode, setViewMode] = useState('columns');

  const selectedSeeds = results?.map(r => r.seed) || [];

  const commonTokenSet = useMemo(() => {
    if (!results || results.length === 0) return new Set();
    
    const generatedTokensList = results.map(r => 
      new Set(r.tokens.slice(promptTokenCount))
    );
    
    if (generatedTokensList.length === 0) return new Set();
    
    const intersection = new Set(generatedTokensList[0]);
    for (let i = 1; i < generatedTokensList.length; i++) {
      for (const token of intersection) {
        if (!generatedTokensList[i].has(token)) {
          intersection.delete(token);
        }
      }
    }
    
    return intersection;
  }, [results, promptTokenCount]);

  if (!results || results.length === 0) return null;

  return (
    <div className="space-y-6">
      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-xl font-semibold text-slate-800">
            生成结果对比
          </h2>
          <div className="flex items-center gap-2">
            <span className="text-sm text-slate-500">视图:</span>
            <button
              onClick={() => setViewMode('columns')}
              className={`px-3 py-1.5 text-sm rounded-lg transition-colors ${
                viewMode === 'columns'
                  ? 'bg-blue-100 text-blue-700'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
              }`}
            >
              多列对比
            </button>
            <button
              onClick={() => setViewMode('detail')}
              className={`px-3 py-1.5 text-sm rounded-lg transition-colors ${
                viewMode === 'detail'
                  ? 'bg-blue-100 text-blue-700'
                  : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
              }`}
            >
              详细分析
            </button>
          </div>
        </div>

        <div className="mb-4 p-3 bg-blue-50 rounded-lg border border-blue-100">
          <div className="flex items-center gap-4 text-sm">
            <div className="flex items-center gap-2">
              <span className="inline-block w-4 h-4 bg-slate-100 border border-slate-300 rounded"></span>
              <span className="text-slate-600">Prompt</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="inline-block w-4 h-4 bg-white border border-slate-200 rounded"></span>
              <span className="text-slate-600">公共 Token</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="inline-block w-4 h-4 bg-amber-50 border border-amber-300 rounded"></span>
              <span className="text-slate-600">不同 Token</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-slate-500">
                所有结果共有的生成 Token: <strong className="text-blue-600">{commonTokenSet.size}</strong> 个
              </span>
            </div>
          </div>
        </div>

        {viewMode === 'columns' && (
          <div className="flex flex-wrap gap-4">
            {results.map((result) => (
              <ResultColumn
                key={result.seed}
                result={result}
                promptTokenCount={promptTokenCount}
                commonTokenSet={commonTokenSet}
                isActive={activeSeed === result.seed}
                onClick={() => setActiveSeed(activeSeed === result.seed ? null : result.seed)}
              />
            ))}
          </div>
        )}

        {viewMode === 'detail' && (
          <DetailedComparison
            results={results}
            pairwiseComparisons={pairwiseComparisons}
            selectedSeeds={selectedSeeds}
            promptTokenCount={promptTokenCount}
          />
        )}
      </div>

      <div className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
        <h3 className="text-lg font-semibold text-slate-800 mb-4">
          完整文本对比
        </h3>
        <div className="grid grid-cols-1 gap-4" style={{ gridTemplateColumns: `repeat(${Math.min(results.length, 3)}, 1fr)` }}>
          {results.map((result) => (
            <div key={result.seed} className="border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-4 py-2 bg-slate-50 border-b border-slate-200">
                <span className="font-medium text-slate-700">Seed {result.seed}</span>
              </div>
              <div className="p-4 max-h-64 overflow-y-auto">
                <pre className="text-sm font-mono text-slate-700 whitespace-pre-wrap">
                  {result.generated_text}
                </pre>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default ResultsDisplay;
