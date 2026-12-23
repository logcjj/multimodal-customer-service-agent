import { knowledge, questions, search } from './preview-knowledge';
import type {
  AgentResponse,
  AgentTrace,
  ConversationDetail,
  Evidence,
  RuntimeEvent,
} from './types';

const agents = [
  ['orchestrator', '主控智能体', '任务编排', '选择处理步骤，汇总本轮结果。'],
  ['general', '通用对话智能体', '常见问答', '处理问候与能力范围说明。'],
  [
    'evidence-gap',
    '证据补全智能体',
    '问题澄清',
    '未命中资料时询问设备和症状。',
  ],
  [
    'memory-curator',
    '会话记忆整理智能体',
    '历史整理',
    '在当前页面保留多轮对话记录。',
  ],
  ['multimodal', '多模态感知智能体', '图片感知', '图片识别需要接入视觉模型。'],
  ['customer-service', '客服业务智能体', '售后服务', '定位退换与保修流程。'],
  ['router', '问题路由', '意图识别', '识别设备类型，区分技术问题和售后请求。'],
  ['knowledge', '知识检索', '说明书检索', '按产品和问题查找相关说明书段落。'],
  ['verifier', '回答验证', '证据核对', '核对回答中的步骤、数值与引用。'],
].map(([id, name, skill, description]) => ({
  id,
  name,
  description,
  short_name: id,
  execution_mode: 'preview',
  status: '示例',
  accent: '',
  skills: [skill],
  tools: id === 'knowledge' ? ['knowledge.search'] : [],
}));
const skills = agents.map((agent) => ({
  id: agent.id,
  name: agent.skills[0],
  owner: agent.name,
  version: 'v1',
  status: '示例',
  description: agent.description,
}));
const tools = [
  {
    id: 'knowledge.search',
    name: 'knowledge.search',
    risk_level: 'low',
    requires_confirmation: false,
    timeout_ms: 5000,
    idempotent: true,
  },
];

// All preview state is scoped to the current page, never to a backend account.
const chats: ConversationDetail[] = [];
const traces: AgentTrace[] = [];
let sequence = 0;
type Payload = { question: string; images: string[]; session_id?: string };
function respond({ question, images, session_id }: Payload): AgentResponse {
  const started = performance.now();
  const request_id = 'demo-' + ++sequence;
  const [hit] = search({
    query: question,
    dataset_ids: [],
    top_n: 1,
    min_score: 0.3,
  }).results;
  const greeting = /^(你好|您好|在吗|hello|hi|谢谢)[!！。？?\s]*$/i.test(
    question.trim(),
  );
  const service = hit?.product?.startsWith('售后');
  const route = hit
    ? service
      ? 'customer_service'
      : 'technical_knowledge'
    : 'evidence_clarification';
  const citations: Evidence[] = hit
    ? [
        {
          evidence_id: request_id + '-1',
          source_type: 'text',
          title: hit.title,
          text: hit.text,
          document_name: hit.product,
          dataset_id: hit.dataset_id,
          document_id: hit.document_id,
          document_version: hit.document_version,
          parent_id: hit.parent_id,
          child_ids: hit.matched_children,
          image_chunk_ids: [],
          asset_ids: [],
          locator_label: '本地资料',
          score: hit.scores.lexical,
          score_breakdown: { lexical: hit.scores.lexical },
          retrieval_stage: '关键词匹配',
        },
      ]
    : [];
  const answer =
    (images.length ? '演示版无法识别图片，以下仅依据文字。\n\n' : '') +
    (hit?.text ??
      (greeting
        ? '你好！我可以查找设备使用和售后资料。'
        : '本地资料暂时没有匹配到这个问题。') +
        ' 可以试试“蓝牙耳机如何配对？”、“洗衣机 E03”或“怎么申请退货？”。');
  const steps = [
    ['orchestrator', '接收问题', '本地文字演示'],
    ['router', '识别问题', route],
    ...(greeting
      ? [['general', '常见问答', '问候']]
      : [['knowledge', '检索资料', hit?.title ?? '没有命中']]),
    ...(service ? [['customer-service', '售后流程', '匹配售后服务说明']] : []),
    ...(!hit && !greeting
      ? [['evidence-gap', '补充信息', '建议提供设备或故障关键词']]
      : []),
    ['verifier', '检查引用', hit ? '已引用本地原文' : '不引用无关资料'],
    ['memory-curator', '整理对话', '仅在当前页面保留'],
  ].map(([agent_id, label, summary]) => ({
    agent_id,
    label,
    summary,
    status: 'completed',
    latency_ms: 0,
  }));
  const trace: AgentTrace = {
    request_id,
    session_id: session_id || 'chat-' + sequence,
    route,
    selected_agents: steps.map((s) => s.agent_id),
    steps,
    spans: [],
    fallback_reason: null,
    total_latency_ms: Math.ceil(performance.now() - started),
    created_at: new Date().toISOString(),
  };
  return {
    request_id,
    session_id: trace.session_id,
    answer,
    route,
    citations,
    assets: [],
    trace,
    routing: {
      initial_route: route,
      final_route: route,
      route_label: route,
      route_reason: hit
        ? '本地文字匹配：' + hit.title
        : '未使用外部模型，当前显示演示提示。',
      coverage_status: hit ? 'covered' : 'clarifiable',
      knowledge_covered: !!hit,
      risk_level: 'low',
      clarification: null,
    },
    verification: {
      passed: true,
      action: hit ? 'quote' : 'clarify',
      confidence: hit?.scores.lexical ?? 0,
      issues: [],
    },
    used_legacy: false,
    timestamp: Date.now() / 1000,
  };
}

function saveTurn(payload: Payload, response: AgentResponse) {
  const at = response.trace.created_at!;
  const id = response.session_id;
  const index = chats.findIndex((chat) => chat.id === id);
  const chat: ConversationDetail =
    index >= 0
      ? chats.splice(index, 1)[0]
      : {
          id,
          owner_id: 'preview',
          title: payload.question.slice(0, 32),
          message_count: 0,
          last_message_preview: '',
          last_route: null,
          state: null,
          turns: [],
          created_at: at,
          updated_at: at,
        };
  chat.turns.push({
    id: response.request_id,
    conversation_id: id,
    ordinal: chat.turns.length + 1,
    request_id: response.request_id,
    user_text: payload.question,
    assistant_text: response.answer,
    attachment_metadata: [],
    response,
    status: 'completed',
    error_code: null,
    initial_route: response.route,
    final_route: response.route,
    route_reason: null,
    coverage_status: null,
    created_at: at,
    completed_at: at,
  });
  chats.unshift({
    ...chat,
    updated_at: at,
    message_count: chat.message_count + 2,
    last_message_preview: response.answer,
    last_route: response.route,
  });
  traces.unshift(response.trace);
}
for (const question of [...questions].reverse()) {
  const payload = { question, images: [] };
  saveTurn(payload, respond(payload));
}
function conversation(id: string) {
  const chat = chats.find((c) => c.id === id);
  if (!chat) throw new Error('对话已删除');
  return chat;
}

const features = {
  dynamic_routing: 'off',
  conversation_history: 'off',
  layered_memory: 'off',
  general_agent: 'off',
};

export const previewApi = {
  readiness: async () => ({
    ...features,
    status: 'preview',
    rollout_mode: 'preview',
    legacy_available: false,
    model_registry: 'off',
    trace_store: 'off',
    llm_model: null,
    llm_configured: false,
    vlm_configured: false,
    embedding_configured: false,
    rerank_configured: false,
    ocr_configured: false,
  }),
  capabilities: async () => ({
    ...features,
    multi_agent: false,
    vision: false,
    skills: false,
    mcp: false,
    memory: false,
    trace: false,
    legacy_fallback: false,
    stream_mode: 'off',
    agent_count: agents.length,
    skill_count: skills.length,
    tool_count: tools.length,
  }),
  ...knowledge,
  agents: async () => agents,
  skills: async () => skills,
  tools: async () => tools,
  mcpServers: async () => [
    {
      id: 'knowledge',
      name: '知识库检索',
      description: '在当前页面的资料中查找问题',
      mode: 'read-only',
      transport: 'Streamable HTTP',
      status: '示例',
      tools: tools.map((tool) => tool.id),
      resources: [],
    },
  ],
  models: async () => [],
  providers: async () => [],
  traces: async () => [...traces],
  conversations: async () => [...chats],
  conversation: async (id: string) => conversation(id),
  renameConversation: async (id: string, _userId: string, title: string) => {
    const chat = conversation(id);
    chat.title = title;
    return { ...chat };
  },
  deleteConversation: async (id: string) => {
    chats.splice(chats.indexOf(conversation(id)), 1);
    for (let i = traces.length - 1; i >= 0; i--)
      if (traces[i].session_id === id) traces.splice(i, 1);
  },
  chat: async (payload: Payload) => respond(payload),
  streamChat: async (
    payload: Payload,
    onEvent: (event: RuntimeEvent) => void,
  ) => {
    const response = respond(payload);
    for (const [i, step] of response.trace.steps.entries()) {
      onEvent({
        ...step,
        sequence: i + 1,
        type: 'agent.completed',
        status: 'completed',
        payload: {},
      });
      await new Promise((resolve) => setTimeout(resolve, 65));
    }
    saveTurn(payload, response);
    return response;
  },
};
