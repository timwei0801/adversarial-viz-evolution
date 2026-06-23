<script setup>
// flagged (red) / passed (green), with optional correctness mark.
const props = defineProps({
  flagged: Boolean,
  correct: { type: Boolean, default: null },
})
</script>

<template>
  <div
    class="inline-flex items-center gap-3 p-3 rounded-lg border font-body-sm font-bold"
    :class="flagged ? 'bg-error/5 border-error/20 text-error' : 'bg-emerald-500/5 border-emerald-500/20 text-emerald-700'"
  >
    <span class="material-symbols-outlined" style="font-variation-settings: 'FILL' 1" :class="flagged ? 'text-error' : 'text-emerald-600'">
      {{ flagged ? 'error' : 'check_circle' }}
    </span>
    <span>
      {{ flagged ? '判為誤導' : '判為誠實' }}<span class="en"> ({{ flagged ? 'flagged' : 'passed' }})</span>
      <template v-if="correct !== null">
        · {{ correct ? '✓ 判斷正確' : '✗ 判斷錯誤' }}<span class="en"> ({{ correct ? 'correct' : 'wrong' }})</span>
      </template>
    </span>
  </div>
</template>
