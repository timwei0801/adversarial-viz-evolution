import { createApp } from 'vue'
import App from './App.vue'
import './style.css'
import { applyLangClass } from './i18n.js'

applyLangClass()
createApp(App).mount('#app')
