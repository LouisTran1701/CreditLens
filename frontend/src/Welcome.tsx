import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";

export function Welcome({ accept }: { accept: () => void }) {
  const [checked, set] = useState(false);
  return (
    <main className="welcome">
      <section aria-labelledby="notice">
        <div className="focusLogo">
          <svg viewBox="0 0 400 128" aria-hidden="true">
            <path className="trace" d="M0 86H90L116 63L137 76L172 40L204 67L236 46L278 73H400" />
            <g className="lensLeft">
              <ellipse
                cx="184"
                cy="64"
                rx="34"
                ry="44"
                transform="rotate(30 184 64)"
                fill="#fbe1d1"
              />
            </g>
            <g className="lensRight">
              <ellipse cx="216" cy="64" rx="34" ry="44" transform="rotate(30 216 64)" fill="none" />
            </g>
          </svg>
          <div>
            Credit<em>Lens</em>
          </div>
        </div>
        <h1 id="notice">Before you begin</h1>
        <p>
          CreditLens is a project demo. Its scores cannot tell you the real-world probability that
          someone will default on a loan.
        </p>
        <p>Use fictional data only. Do not use these results to make lending decisions.</p>
        <label>
          <input type="checkbox" checked={checked} onChange={(e) => set(e.target.checked)} />I
          understand and agree to use this demo for exploration only.
        </label>
        <button type="button" className="primary" disabled={!checked} onClick={accept}>
          Enter CreditLens <ArrowRight />
        </button>
        <Link className="noticeBack" to="/">
          Back to overview
        </Link>
      </section>
    </main>
  );
}
