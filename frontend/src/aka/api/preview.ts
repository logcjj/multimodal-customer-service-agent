import type {
  ConversationDetail,
  Dataset,
  FileAsset,
  KnowledgeDocument,
} from './types';

const timestamp = '2026-09-04T04:00:00Z';
const dates = { created_at: timestamp, updated_at: timestamp };
const files: FileAsset[] = [
  '蓝牙耳机使用手册',
  '无线音箱连接指南',
  '售后服务说明',
].map((name, i) => ({
  id: `sample-file-${i}`,
  original_name: `${name}.pdf`,
  content_hash: '',
  mime_type: 'application/pdf',
  size_bytes: [1843200, 921600, 131072][i],
  storage_path: '',
  status: '示例',
  created_at: timestamp,
}));

const dataset: Dataset = {
  ...dates,
  id: 'sample-manuals',
  name: '音频设备与售后服务',
  description: '蓝牙配对、连接故障与售后服务示例',
  parser_profile: 'manual',
  visibility: 'public',
  published_version: 'v1',
  status: 'published',
  is_system: false,
  retrieval_profile_id: null,
  document_count: files.length,
  parent_count: 28,
  child_count: 96,
  asset_count: 12,
  failed_job_count: 0,
};

const documents: KnowledgeDocument[] = files.map((file) => ({
  ...dates,
  id: `doc-${file.id}`,
  dataset_id: dataset.id,
  file_id: file.id,
  original_name: file.original_name,
  mime_type: file.mime_type,
  parser_profile: dataset.parser_profile,
  enabled: true,
  active_version: dataset.published_version,
  published_version: dataset.published_version,
  latest_job_state: 'completed',
  latest_job_progress: 100,
}));

const agents = [
  ['router', '问题路由', '意图识别', '识别设备类型，区分技术问题和售后请求。'],
  ['retriever', '知识检索', '说明书检索', '按产品和问题查找相关说明书段落。'],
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
  tools: id === 'retriever' ? ['knowledge.search'] : [],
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
const trace = {
  request_id: 'sample-001',
  session_id: 'sample-chat',
  route: 'technical',
  selected_agents: agents.map((agent) => agent.id),
  steps: agents.map((agent, i) => ({
    agent_id: agent.id,
    label: agent.name,
    status: 'completed',
    latency_ms: [20, 120, 40][i],
    summary: ['蓝牙耳机配对问题', '找到使用手册中的配对步骤', '已核对操作顺序'][
      i
    ],
  })),
  spans: [],
  fallback_reason: null,
  total_latency_ms: 180,
  created_at: timestamp,
};
const answer =
  '先确认耳机有电，并断开它和其他设备的连接。让耳机进入配对模式，再打开手机的蓝牙设置，选择耳机名称。如果列表里已有旧记录，请先忽略该设备，再重新配对。';
const conversation: ConversationDetail = {
  ...dates,
  id: trace.session_id,
  owner_id: 'preview',
  title: '蓝牙耳机如何配对？',
  message_count: 2,
  last_message_preview: answer,
  last_route: trace.route,
  state: null,
  turns: [
    {
      id: 'sample-turn',
      conversation_id: trace.session_id,
      ordinal: 1,
      request_id: trace.request_id,
      user_text: '手机搜不到蓝牙耳机，怎么重新配对？',
      assistant_text: answer,
      attachment_metadata: [],
      response: null,
      status: 'completed',
      error_code: null,
      initial_route: trace.route,
      final_route: trace.route,
      route_reason: null,
      coverage_status: null,
      created_at: timestamp,
      completed_at: timestamp,
    },
  ],
};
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
  files: async () => files,
  datasets: async () => [dataset],
  dataset: async () => dataset,
  documents: async () => documents,
  agents: async () => agents,
  skills: async () => skills,
  tools: async () => tools,
  mcpServers: async () => [
    {
      id: 'knowledge',
      name: '知识库检索',
      description: dataset.description,
      mode: 'read-only',
      transport: 'Streamable HTTP',
      status: '示例',
      tools: tools.map((tool) => tool.id),
      resources: [],
    },
  ],
  models: async () => [],
  providers: async () => [],
  traces: async () => [trace],
  conversations: async () => [conversation],
  conversation: async () => conversation,
};
