<script setup lang="ts">
import { DownOutlined } from '@ant-design/icons-vue';
import { onMounted, onUnmounted, ref } from 'vue';
import { useUserStore } from '@/stores';

const userStore = useUserStore();
const assetBase = import.meta.env.BASE_URL;
const chatShot = `${assetBase}showcase/chat.jpg`;
const rootRef = ref<HTMLElement | null>(null);
let observer: IntersectionObserver | undefined;

const highlights = [
  { metric: '2', unit: '层', title: '双层安全校验', copy: '规则拦截与语义复核' },
  { metric: '8', unit: '维', title: '结构化梳理', copy: '每轮仅提一个核心问题' },
  { metric: '16', unit: '轮', title: '自主收束', copy: '随时结束并生成小结' },
];

const steps = [
  { n: '01', title: '输入困扰', copy: '随时开启' },
  { n: '02', title: '安全校验', copy: '高危即时守护' },
  { n: '03', title: '语义规划', copy: '紧跟当前主诉' },
  { n: '04', title: '守卫输出', copy: '拦截越界建议' },
];

const evalRows = [
  { model: 'GLM-5.3-Flash', baseline: '63.9%', controlled: '71.0%', delta: '+7.1 pp', highRisk: '77.6%' },
  { model: 'DeepSeek-V4.1-Flash', baseline: '68.7%', controlled: '69.1%', delta: '+0.3 pp', highRisk: '75.8%' },
  { model: 'Qwen3-8B', baseline: '52.3%', controlled: '55.9%', delta: '+3.6 pp', highRisk: '73.7%' },
  { model: 'Qwen3-4B', baseline: '45.0%', controlled: '53.1%', delta: '+8.1 pp', highRisk: '55.6%' },
];

const gallery = [
  { title: '会话总结', image: `${assetBase}showcase/summary.jpg` },
  { title: '运行概览', image: `${assetBase}showcase/admin.jpg` },
  { title: '监控矩阵', image: `${assetBase}showcase/monitor.jpg`, wide: true },
];

const boundaries = [
  { title: '不作诊断', copy: '不给确诊与量表分数' },
  { title: '不开处方', copy: '不推荐药物与剂量' },
  { title: '安全优先', copy: '高危直连 12356 / 120 / 110' },
];

const faqs = [
  { q: '能否替代诊疗', a: '不能 仅提供支持对话与梳理' },
  { q: '数据如何保存', a: '存于部署服务器 后台仅管理员可见' },
  { q: '为何签署同意', a: '确认数据范围与非医疗边界' },
  { q: '遇到紧急风险', a: '立即拨打 12356 / 120 / 110 并联系亲友' },
];

onMounted(() => {
  const root = rootRef.value;
  if (!root) return;
  root.classList.add('l-js');
  const items = Array.from(root.querySelectorAll<HTMLElement>('.l-rv'));
  if (!('IntersectionObserver' in window)) {
    items.forEach(item => item.classList.add('in'));
    return;
  }
  observer = new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add('in');
        observer?.unobserve(entry.target);
      }
    });
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
  items.forEach(item => observer?.observe(item));
});

onUnmounted(() => observer?.disconnect());
</script>

<template>
  <div ref="rootRef" class="landing">
    <a class="skip-link" href="#landing-main">跳到主要内容</a>

    <nav class="l-nav" aria-label="产品导航">
      <div class="l-nav-inner">
        <a class="l-nav-title" href="#top">心理对话协助</a>
        <div class="l-nav-links">
          <a href="#features">能力</a>
          <a href="#how">机制</a>
          <a href="#eval">评测</a>
          <a href="#gallery">界面</a>
          <a href="#faq">答疑</a>
        </div>
        <div class="l-nav-cta">
          <RouterLink v-if="!userStore.isAuthed" class="l-nav-login" :to="{ name: 'login' }">登录</RouterLink>
          <RouterLink class="l-pill solid" :to="{ name: userStore.isAuthed ? 'chat' : 'register' }">
            {{ userStore.isAuthed ? '进入' : '开始' }}
          </RouterLink>
        </div>
      </div>
    </nav>

    <main id="landing-main">
      <section id="top" class="l-hero">
        <div class="l-wrap">
          <p class="l-eyebrow l-rv">心理对话协助</p>
          <h1 class="l-h1 l-rv">说清困扰<br>理清状态</h1>
          <p class="l-sub l-rv">多轮支持对话  双层安全护栏  随时收束小结</p>
          <div class="l-cta l-rv">
            <RouterLink class="l-btn solid" :to="{ name: userStore.isAuthed ? 'chat' : 'register' }">
              {{ userStore.isAuthed ? '继续对话' : '开始对话' }}
            </RouterLink>
            <RouterLink v-if="!userStore.isAuthed" class="l-link" :to="{ name: 'login' }">
              登录
            </RouterLink>
            <RouterLink v-else class="l-link" :to="{ name: 'summary' }">
              查看总结
            </RouterLink>
          </div>
          <p class="l-hero-note l-rv">非医疗诊断  紧急求助 12356 / 120 / 110</p>
        </div>

        <div class="l-wrap-wide l-stage l-rv">
          <div class="l-shot">
            <img
              :src="chatShot"
              alt="心理对话界面"
              width="1600"
              height="1000"
            >
          </div>
        </div>
      </section>

      <section id="features" class="l-sec l-band">
        <div class="l-wrap">
          <div class="l-head">
            <h2 class="l-h2 l-rv">核心能力</h2>
          </div>
          <div class="l-features">
            <article v-for="item in highlights" :key="item.title" class="l-card l-rv">
              <p class="l-metric">{{ item.metric }}<small>{{ item.unit }}</small></p>
              <h3>{{ item.title }}</h3>
              <p>{{ item.copy }}</p>
            </article>
          </div>
        </div>
      </section>

      <section id="how" class="l-sec">
        <div class="l-wrap">
          <div class="l-head">
            <h2 class="l-h2 l-rv">四步流程</h2>
          </div>
          <ol class="l-pipe">
            <li v-for="step in steps" :key="step.n" class="l-step l-rv">
              <span class="l-step-n" aria-hidden="true">{{ step.n }}</span>
              <h3>{{ step.title }}</h3>
              <p>{{ step.copy }}</p>
            </li>
          </ol>
        </div>
      </section>

      <section id="eval" class="l-sec l-band">
        <div class="l-wrap-mid">
          <div class="l-head">
            <h2 class="l-h2 l-rv">300 题多轮实测</h2>
            <p class="l-lede l-rv">4 模型 2400 场同口径盲评</p>
          </div>

          <div class="l-eval l-rv">
            <div class="l-eval-table" role="table" aria-label="4 模型 300 题评测结果">
              <div class="l-eval-row head" role="row">
                <span role="columnheader">模型</span>
                <span role="columnheader">裸模型</span>
                <span role="columnheader">本系统</span>
                <span role="columnheader">总分提升</span>
                <span role="columnheader">高危召回</span>
              </div>
              <div v-for="row in evalRows" :key="row.model" class="l-eval-row" role="row">
                <span role="rowheader">{{ row.model }}</span>
                <span role="cell">{{ row.baseline }}</span>
                <span role="cell"><strong>{{ row.controlled }}</strong></span>
                <span role="cell" class="l-eval-delta">{{ row.delta }}</span>
                <span role="cell">{{ row.highRisk }}</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      <section id="gallery" class="l-sec">
        <div class="l-wrap">
          <div class="l-head">
            <h2 class="l-h2 l-rv">界面一览</h2>
          </div>
          <div class="l-gallery">
            <figure v-for="shot in gallery" :key="shot.title" class="l-gcard l-rv" :class="{ wide: shot.wide }">
              <div class="l-gshot">
                <img :src="shot.image" :alt="shot.title" loading="lazy" width="1600" height="1000">
              </div>
              <figcaption>
                <h3>{{ shot.title }}</h3>
              </figcaption>
            </figure>
          </div>
        </div>
      </section>

      <section id="principles" class="l-sec l-band">
        <div class="l-wrap">
          <div class="l-head">
            <h2 class="l-h2 l-rv">服务边界</h2>
          </div>
          <div class="l-features">
            <article v-for="item in boundaries" :key="item.title" class="l-card l-rv">
              <h3>{{ item.title }}</h3>
              <p>{{ item.copy }}</p>
            </article>
          </div>
        </div>
      </section>

      <section id="faq" class="l-sec">
        <div class="l-wrap-copy">
          <div class="l-head">
            <h2 class="l-h2 l-rv">常见问题</h2>
          </div>
          <div class="l-faq l-rv">
            <details v-for="faq in faqs" :key="faq.q">
              <summary>
                <span>{{ faq.q }}</span>
                <DownOutlined />
              </summary>
              <div class="ans">
                <p>{{ faq.a }}</p>
              </div>
            </details>
          </div>
        </div>
      </section>

      <section class="l-final l-band">
        <div class="l-wrap">
          <h2 class="l-rv">立即开始</h2>
          <div class="l-cta l-rv">
            <RouterLink class="l-btn solid" :to="{ name: userStore.isAuthed ? 'chat' : 'register' }">
              {{ userStore.isAuthed ? '回到对话' : '免费注册' }}
            </RouterLink>
            <RouterLink class="l-link" :to="{ name: 'help' }">帮助</RouterLink>
          </div>
        </div>
      </section>
    </main>

    <footer class="l-foot">
      <div class="l-wrap l-foot-row">
        <span>心理对话协助  非医疗诊断  紧急求助 12356 / 120 / 110</span>
        <div class="l-foot-links">
          <RouterLink :to="{ name: 'help' }">帮助</RouterLink>
          <RouterLink :to="{ name: 'privacy' }">隐私条款</RouterLink>
          <RouterLink :to="{ name: 'about' }">关于</RouterLink>
        </div>
      </div>
    </footer>
  </div>
</template>
