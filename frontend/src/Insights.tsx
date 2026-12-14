import { useEffect, useRef, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { github, number, pct, modelInfo as info, type Research, type Metric } from "./model";
import { ExplorationPanel, EvaluationPanel, FeaturesPanel, BenchmarkPanel } from "./ResearchPanels";
import "./insights.css";
import snapshot from "./generated/research.json";
// The Python exporter validates tuple lengths and chart series before writing JSON.
const data = snapshot as unknown as Research;

const tabs = ["Data Exploration", "Feature Engineering", "Benchmark", "Evaluation"];
const notebooks = [
  "1_eda_preprocessing",
  "2_feature_engineering",
  "5_model_comparison",
  "3e_neural_network_benchmark",
];
export default function Insights() {
  const [active, select] = useState(0);
  const [sort, setSort] = useState<{ key: Metric; desc: boolean }>({ key: "accuracy", desc: true });
  const strip = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const tab = strip.current?.querySelectorAll("button")[active];
    if (tab && strip.current)
      strip.current.scrollLeft = tab.offsetLeft - (strip.current.clientWidth - tab.offsetWidth) / 2;
  }, [active]);
  return (
    <div className="insights">
      <div className="row insightHeading">
        <h1>
          Model <em>insights</em>
        </h1>
        <aside>
          <strong>Demo model</strong>

          <span>
            MLP · {number(info.rows)} training rows · {info.source}
          </span>
          <small>Refit threshold {pct(info.threshold)}</small>
        </aside>
      </div>
      <div ref={strip} className="researchTabs" role="tablist" aria-label="Research sections">
        {tabs.map((name, i) => (
          <button
            type="button"
            key={name}
            role="tab"
            id={`tab-${i}`}
            aria-controls={`panel-${i}`}
            aria-selected={active === i}
            tabIndex={active === i ? 0 : -1}
            onFocus={(e) => e.currentTarget.scrollIntoView({ inline: "nearest", block: "nearest" })}
            onClick={() => select(i)}
            onKeyDown={(e) => {
              const next: Record<string, number> = {
                Home: 0,
                End: tabs.length - 1,
                ArrowRight: (i + 1) % tabs.length,
                ArrowLeft: (i + tabs.length - 1) % tabs.length,
              };
              if (Object.hasOwn(next, e.key)) {
                e.preventDefault();
                strip.current?.querySelectorAll("button")[next[e.key]].focus();
              }
            }}
          >
            {name}
          </button>
        ))}
      </div>
      {tabs.map((name, i) => (
        <section
          key={name}
          role="tabpanel"
          hidden={i !== active}
          id={`panel-${i}`}
          aria-labelledby={`tab-${i}`}
        >
          {i === active && (
            <div className="stack">
              {i === 0 && <ExplorationPanel data={data.exploration} />}
              {i === 1 && <FeaturesPanel data={data} />}
              {i === 2 && <BenchmarkPanel data={data} sort={sort} change={setSort} />}
              {i === 3 && <EvaluationPanel data={data.evaluation} />}
              <div className="sources">
                <a href={`${github}/blob/main/notebook/${notebooks[i]}.ipynb`}>
                  View {name.toLowerCase()} notebook <ArrowUpRight />
                </a>
                {i === 3 && (
                  <a href={`${github}/blob/main/notebook/3c_random_forest_benchmark.ipynb`}>
                    Random Forest notebook <ArrowUpRight />
                  </a>
                )}
              </div>
            </div>
          )}
        </section>
      ))}
      <p className="methodNote">
        The holdout was evaluated before the final refit. Uploaded loans never change these results.
        Calibration, fairness and external validity remain unverified.
      </p>
    </div>
  );
}
