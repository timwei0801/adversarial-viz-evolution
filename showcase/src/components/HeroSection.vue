<script setup>
import { useI18n } from '../i18n.js'
const { t } = useI18n()
const cards = ['balacc', 'auc', 'fpr', 'causal']
</script>

<template>
  <section id="hero" class="hero">
    <div class="wrap">
      <span class="kicker">{{ t('hero.kicker') }}</span>
      <h1>{{ t('site.title') }}</h1>
      <p class="sub">{{ t('site.subtitle') }}</p>
      <p class="lead">{{ t('hero.lead') }}</p>

      <div class="cards">
        <div v-for="c in cards" :key="c" class="dcard">
          <div class="v">{{ t(`hero.cards.${c}.v`) }}</div>
          <div class="k">{{ t(`hero.cards.${c}.k`) }}</div>
        </div>
      </div>

      <div class="scroll-cue">
        <span class="dot"></span>{{ t('hero.scroll') }}
      </div>
    </div>
  </section>
</template>
