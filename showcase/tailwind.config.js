/** Ported verbatim from the Stitch export (DESIGN.md / code.html tailwind config),
 *  plus an explicit per-chapter accent palette so each screen has its own accent
 *  while sharing one design system. */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{vue,js}'],
  safelist: [
    { pattern: /(bg|text|border|ring|decoration|fill|stroke)-accent-(motiv|hook|method|wall|break|phase2|bug|conclusion)/ },
    { pattern: /(bg|text|border)-accent-(motiv|hook|method|wall|break|phase2|bug|conclusion)\/(5|10|20|30)/ },
  ],
  theme: {
    extend: {
      colors: {
        // Academic editorial palette: deep ink-navy primary (not pure black),
        // soft cool neutrals, generous whitespace.
        primary: '#16202a',
        'on-primary': '#ffffff',
        'primary-container': '#1e3a5f',
        'on-primary-container': '#7c839b',
        'primary-fixed': '#dae2fd',
        'primary-fixed-dim': '#bec6e0',
        'on-primary-fixed': '#131b2e',
        'on-primary-fixed-variant': '#3f465c',
        'inverse-primary': '#bec6e0',
        secondary: '#505f76',
        'on-secondary': '#ffffff',
        'secondary-container': '#d0e1fb',
        'on-secondary-container': '#54647a',
        'secondary-fixed': '#d3e4fe',
        'secondary-fixed-dim': '#b7c8e1',
        'on-secondary-fixed': '#0b1c30',
        'on-secondary-fixed-variant': '#38485d',
        tertiary: '#0d9488',
        'on-tertiary': '#ffffff',
        'tertiary-container': '#271901',
        'on-tertiary-container': '#98805d',
        'tertiary-fixed': '#fcdeb5',
        'tertiary-fixed-dim': '#dec29a',
        'on-tertiary-fixed': '#271901',
        'on-tertiary-fixed-variant': '#574425',
        error: '#ba1a1a',
        'on-error': '#ffffff',
        'error-container': '#ffdad6',
        'on-error-container': '#93000a',
        background: '#f8f9fa',
        'on-background': '#1c2024',
        surface: '#f8f9fa',
        'on-surface': '#1c2024',
        'surface-variant': '#e4e7eb',
        'on-surface-variant': '#5a626c',
        'surface-dim': '#d8dadc',
        'surface-bright': '#ffffff',
        'surface-container-lowest': '#ffffff',
        'surface-container-low': '#fafbfc',
        'surface-container': '#f1f3f5',
        'surface-container-high': '#e9ecef',
        'surface-container-highest': '#e2e6ea',
        'inverse-surface': '#2d3133',
        'inverse-on-surface': '#eff1f3',
        outline: '#8a929c',
        'outline-variant': '#dde2e7',
        'surface-tint': '#1e3a5f',

        // Per-chapter accents (each screen picks one). The methods/critic accent
        // (#0d9488) matches Stitch's `tertiary`.
        // Academic accents: deep, slightly desaturated — refined not neon.
        'accent-motiv': '#1e3a5f', // 動機 deep navy
        'accent-hook': '#0e7490', // 圖會說謊 deep cyan
        'accent-method': '#0f766e', // 方法 / critic deep teal
        'accent-wall': '#b91c1c', // 撞牆 deep red
        'accent-break': '#b45309', // 突破 deep amber
        'accent-phase2': '#2e6e4e', // Phase 2 ink green
        'accent-bug': '#6d28d9', // bug deep purple
        'accent-conclusion': '#1e3a5f', // 結語 deep navy
      },
      borderRadius: {
        DEFAULT: '0.125rem',
        lg: '0.25rem',
        xl: '0.5rem',
        full: '0.75rem',
      },
      spacing: {
        'container-padding': '32px',
        baseline: '4px',
        'section-gap': '64px',
        gutter: '24px',
        'card-padding': '28px',
      },
      fontFamily: {
        // Inter has no CJK glyphs → fall back to the OS's Traditional-Chinese font.
        'data-sm': ['JetBrains Mono', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'monospace'],
        'data-lg': ['JetBrains Mono', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'monospace'],
        'body-lg': ['Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'sans-serif'],
        'headline-lg': ['Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'sans-serif'],
        kicker: ['Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'sans-serif'],
        'headline-md': ['Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'sans-serif'],
        'body-sm': ['Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'sans-serif'],
        display: ['Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', 'sans-serif'],
      },
      fontSize: {
        'data-sm': ['12px', { lineHeight: '16px', letterSpacing: '0.05em', fontWeight: '500' }],
        'data-lg': ['24px', { lineHeight: '32px', fontWeight: '600' }],
        'body-lg': ['16px', { lineHeight: '24px', fontWeight: '400' }],
        'headline-lg': ['28px', { lineHeight: '36px', fontWeight: '600' }],
        kicker: ['12px', { lineHeight: '16px', letterSpacing: '0.1em', fontWeight: '700' }],
        'headline-md': ['20px', { lineHeight: '28px', fontWeight: '600' }],
        'body-sm': ['14px', { lineHeight: '20px', fontWeight: '400' }],
        display: ['36px', { lineHeight: '44px', letterSpacing: '-0.02em', fontWeight: '700' }],
      },
      maxWidth: {
        content: '1440px',
      },
    },
  },
  plugins: [],
}
