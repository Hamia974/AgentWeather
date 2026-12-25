"""One visual system for the whole dashboard: the colours (light and dark) and the CSS.

Roles, not raw colours, are used everywhere else. Observed values are always grey, forecasts always
blue, fallback hours always orange, and in a replay what was observed afterwards is green.
In an explanation (LIME) an effect that raises the forecast is blue and one that lowers it is raspberry; the pair was
checked for colour-blind separation in both themes, and the bars also point right or left. Status colours appear only with a word next to them.
"""
PALETTES = {
    "light": {
        "page": "#f9f9f9", "surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7",
        "axis": "#c2c2c2", "border": "rgba(11,11,11,0.10)", "observed": "#666666", "forecast": "#257de0",
        "fallback": "#f47230", "afterwards": "#00b894", "raises": "#257de0", "lowers": "#c2457a", "info": "#257de0", "warning": "#fbb315", "error": "#dc3c3d", "good": "#0aac23",
    },
    "dark": {
        "page": "#0b0b0b", "surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030",
        "axis": "#474747", "border": "rgba(255,255,255,0.10)", "observed": "#9c9c9c", "forecast": "#338ced",
        "fallback": "#e76624", "afterwards": "#00a888", "raises": "#338ced", "lowers": "#d9598f", "info": "#338ced", "warning": "#fbb315", "error": "#dc3c3d", "good": "#0aac23",
    },
}
# The six US EPA categories keep their familiar colour order; the name is always written out.
AQI_COLORS = {"Good": "#0aac23", "Moderate": "#fbb315", "Unhealthy for sensitive groups": "#f18a59",
              "Unhealthy": "#dc3c3d", "Very unhealthy": "#8f3f97", "Hazardous": "#8a1c3a"}


def palette(theme_type):
    """Colours for 'light' or 'dark'; light when Streamlit does not say."""
    return PALETTES.get(theme_type, PALETTES["light"])


def css(colors):
    variables = "".join(f"--aw-{name}:{value};" for name, value in colors.items())
    return f"<style>:root{{{variables}}}{_RULES}</style>"


_RULES = """
.block-container{max-width:1180px;padding-top:3.2rem;padding-bottom:3rem}
.aw-head{display:flex;flex-wrap:wrap;gap:.5rem 1rem;align-items:center;justify-content:space-between}
.aw-head h1{font-size:1.75rem;font-weight:650;margin:0;padding:0;color:var(--aw-ink);letter-spacing:-.01em}
.aw-head p{margin:.15rem 0 0;color:var(--aw-muted);font-size:.95rem}
.aw-badge{display:inline-flex;align-items:center;gap:.45rem;border:1px solid var(--aw-border);border-radius:999px;
  background:var(--aw-surface);color:var(--aw-ink);font-size:.85rem;font-weight:550;padding:.3rem .8rem;white-space:nowrap}
.aw-dot{width:.6rem;height:.6rem;border-radius:50%;display:inline-block;flex:none}
.aw-section{margin:.6rem 0 .1rem;font-size:1.15rem;font-weight:650;color:var(--aw-ink)}
.aw-sub{color:var(--aw-muted);font-size:.88rem;margin:0}
.aw-notice{display:flex;gap:.7rem;border:1px solid var(--aw-border);border-left:4px solid var(--tone);border-radius:.5rem;
  background:var(--aw-surface);padding:.65rem .9rem;margin-bottom:.5rem;color:var(--aw-ink);font-size:.92rem;line-height:1.45}
.aw-notice .mark{font-weight:700;width:1.1rem;text-align:center;flex:none}
.aw-now{display:grid;grid-template-columns:minmax(280px,1fr) 2fr;gap:.8rem}
.aw-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:.8rem}
.aw-card{background:var(--aw-surface);border:1px solid var(--aw-border);border-radius:.6rem;padding:.9rem 1rem;min-width:0}
.aw-label{color:var(--aw-muted);font-size:.85rem;display:flex;justify-content:space-between;gap:.5rem}
.aw-tag{font-size:.75rem;color:var(--aw-forecast);border:1px solid currentColor;border-radius:.3rem;padding:0 .3rem;
  white-space:nowrap;align-self:flex-start}
.aw-value{color:var(--aw-ink);font-size:1.7rem;font-weight:600;line-height:1.25;margin:.15rem 0}
.aw-value small{font-size:.95rem;font-weight:500;color:var(--aw-muted);margin-left:.2rem}
.aw-note{color:var(--aw-muted);font-size:.84rem;line-height:1.4}
.aw-hero{display:flex;flex-direction:column;justify-content:space-between;gap:.6rem}
.aw-hero .big{font-size:3.4rem;font-weight:650;line-height:1.05;color:var(--aw-ink)}
.aw-hero .cat{font-size:1.05rem;font-weight:600;color:var(--aw-ink);display:flex;align-items:center;gap:.5rem}
.aw-scale{display:flex;gap:2px;position:relative;margin-top:.9rem}
.aw-scale i{display:block;height:8px;flex:1}
.aw-scale i:first-of-type{border-radius:4px 0 0 4px}.aw-scale i:last-of-type{border-radius:0 4px 4px 0}
.aw-scale b{position:absolute;top:-4px;width:4px;height:16px;border-radius:2px;background:var(--aw-ink);
  box-shadow:0 0 0 2px var(--aw-surface);transform:translateX(-2px)}
.aw-ends{display:flex;justify-content:space-between;color:var(--aw-muted);font-size:.75rem;margin-top:.3rem}
.aw-strip{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.8rem;margin-top:.8rem}
.aw-strip .aw-value{font-size:1.1rem}
.aw-legend{display:flex;flex-wrap:wrap;gap:.3rem 1.2rem;color:var(--aw-ink);font-size:.86rem;margin:.2rem 0}
.aw-legend span{display:inline-flex;align-items:center;gap:.45rem}
.aw-key{width:18px;height:3px;border-radius:2px;display:inline-block}
.aw-chart-title{display:flex;flex-wrap:wrap;justify-content:space-between;gap:0 .8rem;color:var(--aw-ink);font-weight:600}
.aw-chart-title small{color:var(--aw-muted);font-weight:400;font-size:.82rem}
[class*="st-key-card_"]{background:var(--aw-surface)}
.aw-line{display:flex;align-items:baseline;gap:.5rem;color:var(--aw-muted);font-size:.88rem}
.aw-text{color:var(--aw-ink);font-size:.95rem;line-height:1.5;margin:.2rem 0}
.aw-cards.four{grid-template-columns:repeat(4,minmax(0,1fr))}
.aw-cards.four .aw-value,.st-key-figures .aw-value{font-size:1.35rem}
.st-key-figures .aw-strip{grid-template-columns:repeat(3,minmax(0,1fr))}
.aw-level{display:grid;grid-template-columns:minmax(150px,1.2fr) 6rem 4fr;gap:.3rem .8rem;align-items:baseline;padding:.3rem 0}
.aw-level .name{display:flex;gap:.5rem;align-items:baseline;font-weight:600;color:var(--aw-ink)}
.aw-level .count{color:var(--aw-ink);font-variant-numeric:tabular-nums}
@media (max-width:820px){.aw-now{grid-template-columns:1fr}.aw-cards{grid-template-columns:repeat(auto-fit,minmax(140px,1fr))}
  .st-key-figures .aw-strip{gap:.4rem}.st-key-figures .aw-card{padding:.6rem .6rem}
  .st-key-figures .aw-value{font-size:1.05rem}
  .aw-cards.four{grid-template-columns:repeat(2,minmax(0,1fr))}
  .aw-level{grid-template-columns:1fr auto}.aw-level .aw-note{grid-column:1/-1}}
"""
_RULES += """
.aw-chip{display:inline-flex;align-items:center;gap:.4rem;font-size:.82rem;font-weight:600;color:var(--aw-ink);
  border:1px solid var(--aw-border);border-radius:999px;padding:.05rem .55rem;white-space:nowrap;background:var(--aw-surface)}
.aw-steps,.aw-entries,.aw-checks{list-style:none;margin:.3rem 0 !important;padding:0 !important;border:1px solid var(--aw-border);border-radius:.6rem;
  background:var(--aw-surface)}
.aw-steps li,.aw-entries li,.aw-checks li{display:grid;gap:.25rem .8rem;align-items:baseline;padding:.55rem .9rem;
  border-top:1px solid var(--aw-border);margin:0 !important}
.aw-steps li:first-child,.aw-entries li:first-child,.aw-checks li:first-child{border-top:none}
.aw-steps li{grid-template-columns:1.4rem minmax(140px,11rem) 8.5rem 1fr}
.aw-entries li{grid-template-columns:auto 1fr;justify-items:start}.aw-entries li .aw-note{grid-column:1/-1}
.aw-checks li{grid-template-columns:7rem minmax(160px,16rem) 1fr}
.aw-steps .n{color:var(--aw-muted);font-variant-numeric:tabular-nums}
.aw-steps .what,.aw-checks .what{color:var(--aw-ink);font-weight:600}
.aw-entries .when{color:var(--aw-ink);font-variant-numeric:tabular-nums;font-size:.86rem}
.aw-report h3{font-size:1.05rem;margin:.3rem 0 .4rem;color:var(--aw-ink)}
.aw-report p{color:var(--aw-ink);font-size:.92rem;line-height:1.5;margin:.3rem 0}
.aw-strip.five{grid-template-columns:repeat(5,minmax(0,1fr))}
@media (max-width:1000px){.aw-strip.five{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:820px){.aw-steps li{grid-template-columns:1.4rem 1fr auto}.aw-steps li .aw-note{grid-column:2/-1}
  .aw-entries li{grid-template-columns:1fr auto}.aw-entries li .aw-note{grid-column:1/-1}
  .aw-checks li{grid-template-columns:auto 1fr}.aw-checks li .aw-note{grid-column:1/-1}}
"""
