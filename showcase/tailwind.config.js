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
        primary: '#000000',
        'on-primary': '#ffffff',
        'primary-container': '#131b2e',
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
        background: '#f7f9fb',
        'on-background': '#191c1e',
        surface: '#f7f9fb',
        'on-surface': '#191c1e',
        'surface-variant': '#e0e3e5',
        'on-surface-variant': '#45464d',
        'surface-dim': '#d8dadc',
        'surface-bright': '#f7f9fb',
        'surface-container-lowest': '#ffffff',
        'surface-container-low': '#f2f4f6',
        'surface-container': '#eceef0',
        'surface-container-high': '#e6e8ea',
        'surface-container-highest': '#e0e3e5',
        'inverse-surface': '#2d3133',
        'inverse-on-surface': '#eff1f3',
        outline: '#76777d',
        'outline-variant': '#c6c6cd',
        'surface-tint': '#565e74',

        // Per-chapter accents (each screen picks one). The methods/critic accent
        // (#0d9488) matches Stitch's `tertiary`.
        'accent-motiv': '#2563eb', // 動機 blue
        'accent-hook': '#0891b2', // 圖會說謊 cyan
        'accent-method': '#0d9488', // 方法 / critic teal
        'accent-wall': '#dc2626', // 撞牆 red
        'accent-break': '#d97706', // 突破 amber
        'accent-phase2': '#059669', // Phase 2 green
        'accent-bug': '#7c3aed', // bug purple
        'accent-conclusion': '#1e3a8a', // 結語 deep blue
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
        'section-gap': '48px',
        gutter: '24px',
        'card-padding': '24px',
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
