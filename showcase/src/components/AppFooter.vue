<script setup>
// static footer, ported from the Stitch export
</script>

<template>
  <footer class="bg-surface-container-lowest border-t border-outline-variant w-full py-12">
    <div class="flex flex-col md:flex-row justify-between items-center px-gutter max-w-content mx-auto gap-8">
      <div class="space-y-2 text-center md:text-left">
        <div class="font-display text-body-lg font-bold text-primary">ADVIZ</div>
        <p class="font-body-sm text-body-sm text-on-surface-variant">
          所有數字皆取自專案 eval 產物，未經美化。<span class="en"> (All figures are real eval outputs, unedited.)</span>
        </p>
      </div>
      <div class="flex gap-12">
        <div class="flex flex-col gap-2">
          <span class="font-bold text-[11px] uppercase tracking-widest text-on-surface-variant">Source</span>
          <a class="font-body-sm text-on-surface-variant hover:text-primary transition-all underline decoration-outline-variant"
             href="https://github.com/timwei0801/adversarial-viz-evolution" target="_blank">GitHub</a>
        </div>
        <div class="flex flex-col gap-2">
          <span class="font-bold text-[11px] uppercase tracking-widest text-on-surface-variant">Documentation</span>
          <a class="font-body-sm text-on-surface-variant hover:text-primary transition-all underline decoration-outline-variant" href="javascript:void(0)">Thesis PDF</a>
        </div>
        <div class="flex flex-col gap-2">
          <span class="font-bold text-[11px] uppercase tracking-widest text-on-surface-variant">Connect</span>
          <a class="font-body-sm text-on-surface-variant hover:text-primary transition-all underline decoration-outline-variant" href="javascript:void(0)">Contact</a>
        </div>
      </div>
    </div>
  </footer>
</template>
