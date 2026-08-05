import { createApp } from 'vue'
import App from './App.vue'
import './style.css'
import { applyLangClass } from './i18n.js'
import { reveal } from './lib/reveal.js'

applyLangClass()
const app = createApp(App)
app.directive('reveal', reveal)
app.mount('#app')
