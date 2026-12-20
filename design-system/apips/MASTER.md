# Design System: APIPS Studio (Editorial Bento Light Redesign)

Generated with `ui-ux-pro-max` (`Editorial Grid / Bento Studio` + `SaaS Trust Blue & Signal Orange CTA` + `Newsreader / Be Vietnam Pro / JetBrains Mono`).

## Visual Direction
- **Theme Mode:** Crisp Light Editorial Studio (dramatically distinct from default dark Streamlit templates)
- **Layout Architecture:** Zero-sidebar floating top navigation + Asymmetric 2-column Split Workbench (`36%` Control Deck / `64%` Interactive Inspection Stage)
- **Canvas:** `#F6F7FB` with subtle architectural dot-grid background + elevated `#FFFFFF` Bento cards (`1px solid #E2E8F0`)

## Color Tokens
| Role | Hex / Value | CSS Variable | Notes |
|------|-------------|--------------|-------|
| Canvas Background | `#F6F7FB` | `--bg-canvas` | Light architectural alabaster |
| Card Surface | `#FFFFFF` | `--bg-card` | Pure white elevated Bento cards |
| Muted Surface | `#EFF3FA` | `--bg-muted` | Subtle tinted containers |
| Primary Brand | `#2563EB` | `--primary` | Trust Cobalt Blue |
| Primary Dark | `#1E40AF` | `--primary-dark` | Hover & deep emphasis |
| Primary Soft | `#EFF6FF` | `--primary-soft` | Tinted cobalt pills & highlights |
| CTA Accent | `#EA580C` | `--accent` | Signal Orange primary action |
| CTA Hover | `#C2410C` | `--accent-hover` | High-contrast orange hover |
| Verified Emerald | `#059669` | `--emerald` | EXIF-0 & RAM-only verification |
| Ink Foreground | `#0F172A` | `--ink` | Deep slate ink (17.4:1 contrast) |
| Secondary Ink | `#475569` | `--ink-muted` | Slate 600 (7.5:1 contrast) |
| Border | `#E2E8F0` | `--border` | Crisp hairline divider |
| Danger | `#DC2626` | `--danger` | Validation / face-not-found alerts |

## Typography
- **Display Serif Accent:** `Newsreader` (italic/semibold editorial emphasis)
- **UI & Headings:** `Be Vietnam Pro` (400, 500, 600, 700, 800 — native Vietnamese diacritics)
- **Telemetry & Specs:** `JetBrains Mono` (400, 500, 600, 700 — `tabular-nums`)

## Interactive Signatures
- Interactive **Before/After Drag-to-Compare Curtain Slider** (100% in-RAM base64 PNG)
- Visual **Protection Level Selector Cards** (`LOW` / `MID` / `HIGH`) with strength bars
- **Bento Telemetry Gauges** with live progress bars against target thresholds
- Zero emojis as structural icons (inline SVG icons throughout)
- Full keyboard `:focus-visible`, `cursor: pointer`, responsive breakpoints, and `prefers-reduced-motion` support
