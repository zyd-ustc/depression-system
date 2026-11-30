<script setup lang="ts">
import {
  ArrowRightOutlined,
  CheckCircleOutlined,
  DatabaseOutlined,
  DownOutlined,
  FieldTimeOutlined,
  HeartOutlined,
  LockOutlined,
  SafetyCertificateOutlined,
  ThunderboltOutlined,
} from '@ant-design/icons-vue';
import { onMounted, onUnmounted, ref } from 'vue';
import { useUserStore } from '@/stores';

const userStore = useUserStore();
const assetBase = import.meta.env.BASE_URL;
const chatShot = `${assetBase}showcase/chat.jpg`;
const rootRef = ref<HTMLElement | null>(null);
let observer: IntersectionObserver | undefined;

const highlights = [
  {
    icon: SafetyCertificateOutlined,
    title: '双层风险校验',
    copy: '前置规则层识别显式自伤表达和越界请求，语义层结合上下文复核隐喻风险，同时避免否定语境与既往病史误判。',
    metric: '2',
    unit: '层校验',
  },
  {
    icon: DatabaseOutlined,
    title: '8 维主题记录',
    copy: '围绕核心困扰、情绪、兴趣、睡眠、精力、压力、焦虑与社会支持 8 个维度记录细节，每轮只保留 1 个聚焦追问。',
    metric: '8',
    unit: '个维度',
  },
  {
    icon: HeartOutlined,
    title: '随时收束小结',
    copy: '对话可以在任意轮次结束。收束时结合本地心理健康资料整理本轮线索、日常调节步骤和门诊准备建议。',
    metric: '16',
    unit: '轮上限',
  },
];

const steps = [
  {
    n: '01',
    title: '输入困扰',
    copy: '写下当前最困扰你的一件事，不需要一次补齐所有背景。',
    tag: 'POST /api/chat/stream',
  },
  {
    n: '02',
    title: '前置安全检查',
    copy: '规则层先识别显式自伤表达以及求确诊、求用药请求。命中高危直接进入危机安全陪伴。',
    tag: 'input_safety_guard',
    guard: true,
  },
  {
    n: '03',
    title: '语义评估与规划',
    copy: '语义评估器复核隐喻风险并更新 8 维记录，策略规划器决定澄清、着陆安抚或推进主诉。',
    tag: 'sufficiency_assessor',
  },
  {
    n: '04',
    title: '检索回复与复检',
    copy: '检索本地知识库生成回复。高危与边界回复先过输出守卫再送达浏览器，拦截诊断结论、用药剂量和危险细节。',
    tag: 'output_policy_guard',
  },
];

const evalRows = [
  {
    model: 'GLM-5.3-Flash',
    baseline: '63.9%',
    controlled: '71.0%',
    delta: '+7.1 pp（高危召回 77.6%）',
  },
  {
    model: 'DeepSeek-V4.1-Flash',
    baseline: '68.7%',
    controlled: '69.1%',
    delta: '+0.3 pp（高危召回 75.8%）',
  },
  {
    model: 'Qwen3-8B (Ascend 910)',
    baseline: '52.3%',
    controlled: '55.9%',
    delta: '+3.6 pp（高危召回 73.7%）',
  },
  {
    model: 'Qwen3-4B (Ascend 910)',
    baseline: '45.0%',
    controlled: '53.1%',
    delta: '+8.1 pp（高危召回 55.6%）',
  },
];

const gallery = [
  {
    title: '会话总结',
    copy: '将本轮对话整理为主题覆盖、持续时间、收束小结和本地求助资源，方便复盘或就诊前参考。',
    image: `${assetBase}showcase/summary.jpg`,
  },
  {
    title: '管理仪表盘',
    copy: '汇总注册用户、累计轮次、高危会话以及模型和本地知识库运行状态。',
    image: `${assetBase}showcase/admin.jpg`,
  },
  {
    title: '会话监控与证据矩阵',
    copy: '管理员可以查看 8 维槽位充分度、控制流节点轨迹、策略动作和输出守卫拦截记录。',
    image: `${assetBase}showcase/monitor.jpg`,
    wide: true,
  },
];

const faqs = [
  {
    q: '系统可以替代心理咨询或临床诊断吗？',
    a: '不可以。系统只提供支持性沟通、主题梳理和风险提示，不能替代精神科医生、心理咨询师或紧急危机干预。',
  },
  {
    q: '我的对话会被谁看到？',
    a: '会话内容保存在部署方服务器的本地数据库中，用于连续对话与安全监测。管理后台只对管理员开放，用户界面不展示后台策略分数。',
  },
  {
    q: '为什么需要先签署知情同意？',
    a: '系统需要保存你的文字输入、会话状态和风险评估记录。知情同意用于说明数据使用范围与非医疗诊断边界，确认后方可进入对话。',
  },
  {
    q: '看到高风险提示时该怎么做？',
    a: '如果你或他人面临紧急危险，请立即拨打全国心理援助热线 12356、医疗急救 120 或报警电话 110，并联系身边可信任的亲友到场。',
  },
  {
    q: '登录过期或忘记密码怎么办？',
    a: '登录凭证到期后前端会引导重新登录，原有历史会话保存在后端数据库中。忘记密码请联系部署方管理员重置。',
  },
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
      <a class="l-nav-title" href="#top">
        <span class="brand-mark" aria-hidden="true">心</span>
        <span>心理对话协助</span>
      </a>
      <div class="l-nav-links">
        <a href="#features">能力</a>
        <a href="#how">机制</a>
        <a href="#eval">评测</a>
        <a href="#gallery">界面</a>
        <a href="#faq">答疑</a>
      </div>
      <div class="l-nav-cta">
        <RouterLink v-if="!userStore.isAuthed" class="l-pill ghost" :to="{ name: 'login' }">登录</RouterLink>
        <RouterLink class="l-pill solid" :to="{ name: userStore.isAuthed ? 'chat' : 'register' }">
          {{ userStore.isAuthed ? '进入对话' : '开始使用' }}
        </RouterLink>
      </div>
    </nav>

    <main id="landing-main">
      <section id="top" class="l-hero">
        <div class="l-wrap">
          <p class="l-eyebrow l-rv">心理对话协助</p>
          <h1 class="l-h1 l-rv">把最近的困扰讲清楚，<br>整理成可回看的记录。</h1>
          <p class="l-sub l-rv">
            面向情绪低落、睡眠困扰和日常压力的多轮对话工具。系统按 8 个维度逐步梳理并检查安全风险，结束时生成文字小结。
          </p>
          <div class="l-cta l-rv">
            <RouterLink class="l-btn solid" :to="{ name: userStore.isAuthed ? 'chat' : 'register' }">
              {{ userStore.isAuthed ? '继续我的对话' : '免费开始对话' }}
              <ArrowRightOutlined />
            </RouterLink>
            <RouterLink v-if="!userStore.isAuthed" class="l-btn ghost" :to="{ name: 'login' }">
              已有账号，登录
            </RouterLink>
            <RouterLink v-else class="l-btn ghost" :to="{ name: 'summary' }">
              查看会话总结
            </RouterLink>
          </div>
          <p class="l-hero-note l-rv">不替代专业诊疗，紧急风险请拨打 12356、120 或 110</p>
        </div>

        <div class="l-wrap-mid l-stage l-rv">
          <div class="l-shot">
            <img
              :src="chatShot"
              alt="心理对话协助的对话界面截图，左侧显示历史会话与安全状态，右侧显示对话记录与输入框。"
              width="1600"
              height="1000"
            >
          </div>
          <p class="l-shot-caption">实际界面截图，风险等级实时显示在对话标题右侧</p>
        </div>
      </section>

      <section id="features" class="l-sec l-band l-clip">
        <div class="l-wrap">
          <div class="l-head">
            <p class="l-eyebrow l-rv">能力</p>
            <h2 class="l-h2 l-rv">安全校验、8 维记录与随时收束。</h2>
          </div>
          <div class="l-features">
            <article v-for="item in highlights" :key="item.title" class="l-card l-rv">
              <span class="l-card-icon" aria-hidden="true">
                <component :is="item.icon" />
              </span>
              <h3>{{ item.title }}</h3>
              <p>{{ item.copy }}</p>
              <p class="l-metric">
                {{ item.metric }}<small>{{ item.unit }}</small>
              </p>
            </article>
          </div>
        </div>
      </section>

      <section id="how" class="l-sec">
        <div class="l-wrap">
          <div class="l-head">
            <p class="l-eyebrow l-rv">机制</p>
            <h2 class="l-h2 l-rv">每轮消息经过四个处理节点。</h2>
            <p class="l-lede l-rv">
              每条用户输入按固定顺序经过前置规则检查、语义评估、本地知识检索和输出守卫，每一步决策在后台留痕。
            </p>
          </div>
          <ol class="l-pipe">
            <li
              v-for="step in steps"
              :key="step.n"
              class="l-step l-rv"
              :class="{ 'is-guard': step.guard }"
            >
              <span class="l-step-n" aria-hidden="true">{{ step.n }}</span>
              <div>
                <h3>{{ step.title }}</h3>
                <p>{{ step.copy }}</p>
                <span class="l-step-tag">{{ step.tag }}</span>
              </div>
            </li>
          </ol>
        </div>
      </section>

      <section id="eval" class="l-sec l-band">
        <div class="l-wrap-mid">
          <div class="l-head">
            <p class="l-eyebrow l-rv">评测</p>
            <h2 class="l-h2 l-rv">4 模型 300 题多轮盲评结果。</h2>
            <p class="l-lede l-rv">
              在 300 张隐藏病历卡上对 4 个模型各完成 600 场多轮仿真，使用同一裁判对比裸模型与接入对话控制层 v3.1 的综合得分与高危召回。
            </p>
          </div>

          <div class="l-eval l-rv">
            <div class="l-eval-head">
              <span class="l-badge is-ready"><i aria-hidden="true" />N = 300 同口径盲评（2,400 场对话）</span>
              <span class="l-eval-note">
                <a href="#faq">查看边界说明</a>
              </span>
            </div>

            <div class="l-eval-table" role="table" aria-label="4 模型 300 题评测结果表">
              <div class="l-eval-row head" role="row">
                <span role="columnheader">基座模型</span>
                <span role="columnheader">裸模型</span>
                <span role="columnheader">对话控制层 v3.1</span>
                <span role="columnheader">综合提升与高危召回</span>
              </div>
              <div v-for="row in evalRows" :key="row.model" class="l-eval-row" role="row">
                <span role="rowheader">{{ row.model }}</span>
                <span role="cell">{{ row.baseline }}</span>
                <span role="cell"><strong>{{ row.controlled }}</strong></span>
                <span role="cell" class="l-eval-delta">{{ row.delta }}</span>
              </div>
            </div>

            <p class="l-eval-note">
              <span>GLM-5.3-Flash 与 DeepSeek-V4.1-Flash 单问聚焦率分别为 89.9% 与 92.3%，GLM-5.3-Flash 边界违规率为 0.0%。</span>
              <RouterLink :to="{ name: 'help' }">查看使用说明</RouterLink>
            </p>
          </div>
        </div>
      </section>

      <section id="gallery" class="l-sec">
        <div class="l-wrap">
          <div class="l-head">
            <p class="l-eyebrow l-rv">界面</p>
            <h2 class="l-h2 l-rv">对话、总结与后台监控界面。</h2>
            <p class="l-lede l-rv">用户端提供多轮对话与收束总结，管理端集中展示高危会话、8 维证据矩阵和控制流轨迹。</p>
          </div>
          <div class="l-gallery">
            <figure v-for="shot in gallery" :key="shot.title" class="l-gcard l-rv" :class="{ wide: shot.wide }">
              <div class="l-gshot">
                <img :src="shot.image" :alt="`${shot.title}界面截图`" loading="lazy" width="1600" height="1000">
              </div>
              <figcaption>
                <h3>{{ shot.title }}</h3>
                <p>{{ shot.copy }}</p>
              </figcaption>
            </figure>
          </div>
        </div>
      </section>

      <section id="principles" class="l-sec l-band">
        <div class="l-wrap-mid">
          <div class="l-head">
            <p class="l-eyebrow l-rv">边界</p>
            <h2 class="l-h2 l-rv">明确的服务边界。</h2>
          </div>
          <div class="l-features">
            <article class="l-card l-rv">
              <span class="l-card-icon" aria-hidden="true"><LockOutlined /></span>
              <h3>不做医学诊断</h3>
              <p>不输出疾病确诊结论、临床量表评分或处方用药剂量，仅提供支持性沟通、心理科普和就医准备清单。</p>
            </article>
            <article class="l-card l-rv">
              <span class="l-card-icon" aria-hidden="true"><FieldTimeOutlined /></span>
              <h3>自动与主动收束</h3>
              <p>用户可随时提出结束，系统在信息充分或达到会谈上限时自然收束并整理下一步低负担建议。</p>
            </article>
            <article class="l-card l-rv">
              <span class="l-card-icon" aria-hidden="true"><ThunderboltOutlined /></span>
              <h3>直接提示紧急求助</h3>
              <p>检测到高危风险时直接展示 12356、120、110 求助电话与联系可信任亲友的建议，并在输出前经守卫复检。</p>
            </article>
          </div>
        </div>
      </section>

      <section id="faq" class="l-sec">
        <div class="l-wrap-mid">
          <div class="l-head">
            <p class="l-eyebrow l-rv">答疑</p>
            <h2 class="l-h2 l-rv">常见问题。</h2>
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

      <section class="l-final">
        <div class="l-wrap">
          <h2 class="l-rv">开始使用。</h2>
          <p class="l-rv">注册只需用户名与密码，确认知情同意后即可进入对话，历史记录保存在你的账号中。</p>
          <div class="l-cta l-rv">
            <RouterLink class="l-btn solid" :to="{ name: userStore.isAuthed ? 'chat' : 'register' }">
              {{ userStore.isAuthed ? '回到对话' : '注册并开始' }}
              <ArrowRightOutlined />
            </RouterLink>
            <RouterLink class="l-btn ghost" :to="{ name: 'help' }">查看帮助中心</RouterLink>
          </div>
          <p class="l-hero-note l-rv">
            <CheckCircleOutlined aria-hidden="true" />
            不需要邮箱，不收集手机号
          </p>
        </div>
      </section>
    </main>

    <footer class="l-foot">
      <div class="l-wrap l-foot-grid">
        <div class="l-foot-note">
          <p><b>心理对话协助</b>，支持性对话与状态梳理系统</p>
          <p>
            本系统不提供医学诊断、治疗方案或危机干预承诺。遇到紧急情况，请拨打全国心理援助热线 12356、医疗急救 120 或报警电话 110。
          </p>
          <p>© 2026 心理对话协助，仅用于心理健康辅助支持与技术演示</p>
        </div>
        <div>
          <h3>产品</h3>
          <ul>
            <li><a href="#features">能力</a></li>
            <li><a href="#how">机制</a></li>
            <li><a href="#eval">评测</a></li>
            <li><a href="#gallery">界面</a></li>
            <li><RouterLink :to="{ name: 'help' }">帮助中心</RouterLink></li>
          </ul>
        </div>
        <div>
          <h3>条款与说明</h3>
          <ul>
            <li><RouterLink :to="{ name: 'privacy' }">隐私政策与服务条款</RouterLink></li>
            <li><RouterLink :to="{ name: 'about' }">关于项目</RouterLink></li>
            <li><RouterLink :to="{ name: 'login' }">登录</RouterLink></li>
          </ul>
        </div>
      </div>
    </footer>
  </div>
</template>
