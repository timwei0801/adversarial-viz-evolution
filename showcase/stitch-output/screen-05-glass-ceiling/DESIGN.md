---
name: ADVIZ Academic Dashboard
colors:
  surface: '#f7f9fb'
  surface-dim: '#d8dadc'
  surface-bright: '#f7f9fb'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#f2f4f6'
  surface-container: '#eceef0'
  surface-container-high: '#e6e8ea'
  surface-container-highest: '#e0e3e5'
  on-surface: '#191c1e'
  on-surface-variant: '#45464d'
  inverse-surface: '#2d3133'
  inverse-on-surface: '#eff1f3'
  outline: '#76777d'
  outline-variant: '#c6c6cd'
  surface-tint: '#565e74'
  primary: '#000000'
  on-primary: '#ffffff'
  primary-container: '#131b2e'
  on-primary-container: '#7c839b'
  inverse-primary: '#bec6e0'
  secondary: '#505f76'
  on-secondary: '#ffffff'
  secondary-container: '#d0e1fb'
  on-secondary-container: '#54647a'
  tertiary: '#000000'
  on-tertiary: '#ffffff'
  tertiary-container: '#271901'
  on-tertiary-container: '#98805d'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#dae2fd'
  primary-fixed-dim: '#bec6e0'
  on-primary-fixed: '#131b2e'
  on-primary-fixed-variant: '#3f465c'
  secondary-fixed: '#d3e4fe'
  secondary-fixed-dim: '#b7c8e1'
  on-secondary-fixed: '#0b1c30'
  on-secondary-fixed-variant: '#38485d'
  tertiary-fixed: '#fcdeb5'
  tertiary-fixed-dim: '#dec29a'
  on-tertiary-fixed: '#271901'
  on-tertiary-fixed-variant: '#574425'
  background: '#f7f9fb'
  on-background: '#191c1e'
  surface-variant: '#e0e3e5'
typography:
  display:
    fontFamily: Inter
    fontSize: 36px
    fontWeight: '700'
    lineHeight: 44px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
  headline-md:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-sm:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  data-lg:
    fontFamily: JetBrains Mono
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  data-sm:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.05em
  kicker:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '700'
    lineHeight: 16px
    letterSpacing: 0.1em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  baseline: 4px
  container-padding: 32px
  gutter: 24px
  section-gap: 48px
  card-padding: 24px
---

## Brand & Style
The design system is engineered for high-fidelity academic discourse, specifically for the presentation of complex data regarding "Adversarial Self-Evolving Visualization." The brand personality is **authoritative, analytical, and meticulously structured**, evoking the credibility of a peer-reviewed journal combined with the efficiency of a modern SaaS analytical tool.

The visual style is **Corporate Modern with a "Paper" Aesthetic**. It utilizes a light-mode foundation that mimics high-quality tactile paper (off-white surfaces) while maintaining a strict, systematic grid. The interface prioritizes data density and legibility, using sophisticated grays to establish hierarchy, allowing the nine specific research accents to guide the user's focus through the thesis narrative. It avoids unnecessary decoration, focusing instead on the relationship between "Honest" and "Misleading" data states.

## Colors
The palette is rooted in a "Modern Research" aesthetic. The base is a clean, neutral slate, utilizing varying shades of white and cool-gray to create a non-distracting environment for data analysis.

- **Backgrounds:** Use `#F8FAFC` (Slate 50) for the primary workspace and `#FFFFFF` for elevated cards to create a subtle "paper-on-desk" depth.
- **Typography:** Primary text uses `#0F172A` (Slate 900) for maximum contrast and readability. Secondary labels use `#64748B`.
- **Functional Accents:** The nine research-specific colors are used sparingly for categorization, status chips, and data series. They are calibrated to maintain a professional "journal" feel while providing distinct semantic meaning for the thesis chapters.

## Typography
The system employs a dual-font strategy: **Inter** handles all narrative and UI elements for its exceptional readability and neutral tone, while **JetBrains Mono** is reserved for data values, coordinates, and technical parameters to signal precision.

**Localization Strategy:**
All headers and labels use a **Traditional Chinese (Primary) + English (Secondary)** format. 
- Example: 關鍵洞察 (Key Insights).
- The English text should be set in a slightly smaller size or a lighter weight (Slate 500) to maintain visual focus on the primary Chinese content while providing international context.

## Layout & Spacing
The layout follows a **Strict 12-Column Fluid Grid** with a maximum content width of 1440px. The spacing rhythm is based on a 4px/8px incremental system.

- **Desktop:** 32px outer margins, 24px gutters.
- **Sectioning:** Vertical rhythm is aggressive, with 48px gaps between major research sections to prevent cognitive overload.
- **Data Comparison:** Use a 50/50 split for "Honest vs Misleading" frames, separated by a 1px vertical divider with a central "VS" badge.
- **Footer:** A "Key Takeaway" bar is pinned to the bottom of the viewport or section, spanning the full width with high-contrast background to anchor the conclusion.

## Elevation & Depth
This design system avoids heavy shadows, favoring **Tonal Layers** and **Low-Contrast Outlines** to maintain a "scientific paper" clarity.

- **Base Layer:** `#F8FAFC` (The surface).
- **Component Layer:** White (`#FFFFFF`) with a 1px border of `#E2E8F0`. No shadow.
- **Interactive Layer:** Subtle 2px "Soft Bloom" shadow (Color: `Slate 900`, Opacity: 4%) to indicate hover states on clickable data cards.
- **Caveat Boxes:** These do not use elevation but rather a solid 4px left-border accent using the specific research color to "contain" the text within the grid.

## Shapes
The shape language is **Soft (0.25rem)**. This provides a professional edge that is modern but not overly playful.

- **Pills:** Verdict pills (Red/Green) and kicker chips use a fully rounded (999px) radius to contrast against the more rigid 4px corners of cards and frames.
- **Comparison Frames:** Use a 4px radius with a dashed border for "Misleading" states and a solid 1px border for "Honest" states.

## Components

### Data Stat Cards
Cards feature a `data-lg` (JetBrains Mono) value in the center, a `body-sm` label below, and a small trend indicator at the top right. The background is white with a 1px border.

### Section Headers with Kicker Chips
Headers consist of a `kicker` chip (using one of the 9 accent colors) followed by a `headline-md` title in Traditional Chinese and a `body-sm` parenthetical English subtitle.

### Verdict Pills
Used to denote the integrity of a visualization.
- **Honest (誠實):** Green background (10% opacity) with dark green text.
- **Misleading (誤導):** Red background (10% opacity) with dark red text.

### Comparison Frames
A specialized container for "Honest vs Misleading" visuals. The "Misleading" side uses a subtle diagonal hatch pattern in the background (`#F1F5F9`) to visually signify "interference" or "adversarial" nature.

### Caveat Boxes
Informational asides with a 4px left-hand border color-coded to the thesis chapter. These use a slightly off-white background (`#F1F5F9`) to differentiate from primary content.

### Key Takeaway Footer Bar
A high-contrast bar (Slate 900) that sits at the end of sections. Text is white, using `headline-md` for the primary takeaway summary.