import React, { useState, useMemo } from 'react';

function TextSegment({ text, type, start, end, tokenId }) {
  let bgColor = 'bg-white';
  let borderColor = 'border-slate-200';
  let textColor = 'text-slate-800';
  
  if (type === 'prompt') {
    bgColor = 'bg-slate-100';
    borderColor = 'border-slate-300';
    textColor = 'text-slate-600';
  } else if (type === 'different') {
    bgColor = 'bg-amber-50';
    borderColor = 'border-amber-300';
    textColor = 'text-amber-800';
  }
  
  return (
    <span
      className={`inline-flex items-center px-1 py-0.5 m-0.5 rounded text-sm font-mono border ${bgColor} ${borderColor} ${textColor} transition-colors hover:opacity-80`}
      title={`位置 [${start}-${end}] | Token ID: ${tokenId} | ${type === 'prompt' ? 'Prompt' : type === 'different' ? '不同' : '公共'}`}
    >
      {text}
    </span>
  );
}

function buildTextSegments(text, tokenSpans, promptTokenCount, promptCharCount) {
  const segments = [];
  
  for (let i = 0; i < tokenSpans.length; i++) {
    const span = tokenSpans[i];
    const segmentText = text.substring(span.start, span.end);
    
    let type = 'common';
    if (i < promptTokenCount) {
      type = 'prompt';
    } else if (!span.is_common) {
      type = 'different';
    }
    
    if (segmentText) {
      segments.push({
        text: segmentText,
        type,
        start: span.start,
        end: span.end,
        tokenId: span.token_id,
        tokenIndex: i,
      });
    }
  }
  
  return segments;
}

function ResultColumn({ result, isActive, onClick }) {
  const segments = useMemo(() => {
    return buildTextSegments(
      result.generated_text,
      result.token_spans,
      result.prompt_token_count,
      result.prompt_char_count
    );
  }, [result]);
  
  const promptSegments = segments.filter(s => s.type === 'prompt');
  const generatedSegments = segments.filter(s => s.type !== 'prompt');
  
  const commonCount = generatedSegments.filter(s => s.type === 'common').length;
  const differentCount = generatedSegments.filter(s => s.type === 'different').length;
  const totalGenerated = generatedSegments.length;
  
  const uniquePercentage = totalGenerated > 0 
    ? ((differentCount / totalGenerated) * 100).toFixed(1)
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
              {totalGenerated} tokens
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
            {promptSegments.map((seg, idx) => (
              <TextSegment
                key={`prompt-${idx}`}
                text={seg.text}
                type={seg.type}
                start={seg.start}
                end={seg.end}
                tokenId={seg.tokenId}
              />
            ))}
          </div>
        </div>
        
        <div className="border-t border-slate-100 pt-3">
          <p className="text-xs text-slate-500 mb-1 font-medium">
            生成内容: <span className="text-emerald-600">{commonCount} 公共</span> / <span className="text-amber-600">{differentCount} 不同</span>
          </p>
          <div className="flex flex-wrap">
            {generatedSegments.map((seg, idx) => (
              <TextSegment
                key={`gen-${idx}`}
                text={seg.text}
                type={seg.type}
                start={seg.start}
                end={seg.end}
                tokenId={seg.tokenId}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function DetailedComparison({ results, pairwiseComparisons, selectedSeeds }) {
  const [referenceSeed, setReferenceSeed] = useState(selectedSeeds[0] || null);
  
  const comparisons = useMemo(() => {
    if (!referenceSeed || !pairwiseComparisons) return [];
    
    const comps = pairwiseComparisons.filter(
      pc => pc.seed1 === referenceSeed || pc.seed2 === referenceSeed
    );
    
    return comps.map(pc => {
      const otherSeed = pc.seed1 === referenceSeed ? pc.seed2 : pc.seed1;
      return {
        ...pc,
        otherSeed,
      };
    }).sort((a, b) => a.otherSeed - b.otherSeed);
  }, [referenceSeed, pairwiseComparisons]);

  const referenceResult = results?.find(r => r.seed === referenceSeed);

  function buildLcsHighlightedText(result, lcsTokenIds) {
    if (!result || !lcsTokenIds) return [];
    
    const segments = [];
    const lcsSet = new Set(lcsTokenIds);
    
    for (let i = 0; i < result.token_spans.length; i++) {
      const span = result.token_spans[i];
      const segmentText = result.generated_text.substring(span.start, span.end);
      
      let type = 'different';
      if (i < result.prompt_token_count) {
        type = 'prompt';
      } else if (lcsSet.has(span.token_id)) {
        type = 'common';
      }
      
      if (segmentText) {
        segments.push({
          text: segmentText,
          type,
          start: span.start,
          end: span.end,
          tokenId: span.token_id,
        });
      }
    }
    
    return segments;
  }

  if (!comparisons || comparisons.length === 0) return null;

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
        {comparisons.map((comp, idx) => {
          const otherResult = results?.find(r => r.seed === comp.otherSeed);
          
          const refSegments = referenceResult 
            ? buildLcsHighlightedText(referenceResult, comp.lcs_token_ids)
            : [];
          const otherSegments = otherResult
            ? buildLcsHighlightedText(otherResult, comp.lcs_token_ids)
            : [];
          
          const refPromptCount = referenceResult?.prompt_token_count || 0;
          const otherPromptCount = otherResult?.prompt_token_count || 0;
          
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
                    Seed {referenceSeed} (参考)
                  </p>
                  <div className="flex flex-wrap p-3 bg-slate-50 rounded-lg max-h-48 overflow-y-auto">
                    {refSegments.map((seg, i) => (
                      <TextSegment
                        key={i}
                        text={seg.text}
                        type={seg.type}
                        start={seg.start}
                        end={seg.end}
                        tokenId={seg.tokenId}
                      />
                    ))}
                  </div>
                </div>
                
                <div>
                  <p className="text-sm font-medium text-slate-700 mb-2">
                    Seed {comp.otherSeed}
                  </p>
                  <div className="flex flex-wrap p-3 bg-slate-50 rounded-lg max-h-48 overflow-y-auto">
                    {otherSegments.map((seg, i) => (
                      <TextSegment
                        key={i}
                        text={seg.text}
                        type={seg.type}
                        start={seg.start}
                        end={seg.end}
                        tokenId={seg.tokenId}
                      />
                    ))}
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ResultsDisplay({ results, pairwiseComparisons, commonTokenIds, promptTokenCount }) {
  const [activeSeed, setActiveSeed] = useState(null);
  const [viewMode, setViewMode] = useState('columns');

  const selectedSeeds = results?.map(r => r.seed) || [];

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
          <div className="flex flex-wrap items-center gap-6 text-sm">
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
                所有结果共有的生成 Token ID: <strong className="text-blue-600">{commonTokenIds?.length || 0}</strong> 个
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
