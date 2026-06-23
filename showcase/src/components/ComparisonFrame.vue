<script setup>
// Honest-vs-Misleading side-by-side frame with a central VS divider.
// Slots: honest, misleading. Optional captions + P(mis) per side.
defineProps({
  honestPmis: { type: Number, default: null },
  misPmis: { type: Number, default: null },
  honestLabelZh: { type: String, default: '誠實' },
  misLabelZh: { type: String, default: '誤導' },
})
</script>

<template>
  <div class="bg-white border border-outline-variant rounded-xl overflow-hidden shadow-sm">
    <div class="grid grid-cols-2 relative">
      <!-- honest side -->
      <div class="p-4 border-r border-outline-variant">
        <div class="flex items-center justify-between mb-2">
          <span class="inline-flex px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-700 text-[11px] font-bold">
            {{ honestLabelZh }}<span class="en"> (Honest)</span>
          </span>
          <span v-if="honestPmis !== null" class="font-data-sm text-emerald-700">P {{ honestPmis.toFixed(2) }}</span>
        </div>
        <div class="aspect-[4/3] bg-surface-container-low rounded-lg flex items-center justify-center overflow-hidden">
          <slot name="honest"><span class="material-symbols-outlined text-outline text-3xl">bar_chart</span></slot>
        </div>
      </div>
      <!-- misleading side -->
      <div class="p-4 hatch-pattern">
        <div class="flex items-center justify-between mb-2">
          <span class="inline-flex px-2 py-0.5 rounded-full bg-error/10 text-error text-[11px] font-bold">
            {{ misLabelZh }}<span class="en"> (Misleading)</span>
          </span>
          <span v-if="misPmis !== null" class="font-data-sm text-error">P {{ misPmis.toFixed(2) }}</span>
        </div>
        <div class="aspect-[4/3] bg-white rounded-lg flex items-center justify-center overflow-hidden">
          <slot name="misleading"><span class="material-symbols-outlined text-outline text-3xl">bar_chart</span></slot>
        </div>
      </div>
      <!-- VS badge -->
      <div class="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 rounded-full bg-primary text-white text-[11px] font-bold flex items-center justify-center z-10">
        VS
      </div>
    </div>
  </div>
</template>
