import type {
  ChildChunk,
  Dataset,
  FileAsset,
  KnowledgeDocument,
  RetrievalExplanation,
  RetrievalProfile,
  RetrievalResult,
  VectorMapResponse,
} from './types';

const samples = [
  [
    '蓝牙耳机使用手册',
    '蓝牙耳机如何配对？',
    '耳机 配对 蓝牙 搜不到 连接不上',
    '先确认耳机有电，并断开它和其他设备的连接。让耳机进入配对模式，再打开手机的蓝牙设置，选择耳机名称。如果列表里已有旧记录，请先忽略该设备，再重新配对。',
  ],
  [
    '无线音箱连接指南',
    '无线音箱连接后没有声音怎么办？',
    '音箱 没声音 无声 音量',
    '检查手机的媒体输出是否选中了音箱，分别调高手机和音箱的音量。若使用音频线，请确认音箱切换到了对应的输入模式。',
  ],
  [
    '售后服务说明',
    '设备故障，修不好可以退货吗？',
    '售后 退货 退款 保修 换货 维修 发票',
    '请准备订单号、购买凭证和故障说明，在订单详情中选择申请售后。可否退换取决于购买渠道、时间和检测结果，演示系统不会提交真实申请。',
  ],
  [
    '洗衣机故障排查',
    '洗衣机出现 E03 怎么处理？',
    '洗衣机 e03 排水 故障码',
    '不同型号的 E03 含义可能不同。请先暂停运行，记录完整型号和屏幕提示。若说明书确认是排水异常，可在断电后检查外部排水管是否弯折；不要自行拆机。',
  ],
  [
    '空气净化器保养',
    '空气净化器滤网如何清洁？',
    '空气净化器 滤网 滤芯 清洁 清洗',
    '先关机并拔掉电源，按说明书取出滤网。只有标明可水洗的预滤网才能冲洗，完全晾干后再装回。不可水洗的滤芯应按说明书更换。',
  ],
  [
    '路由器快速入门',
    'Wi-Fi 连不上怎么办？',
    'wifi wi-fi 无线网 路由器 断网 网络',
    '先确认其他设备能否联网，再核对网络名称和密码。若只有一台设备异常，可忽略该网络后重新连接。所有设备都无法联网时，请检查宽带线路和路由器指示灯。',
  ],
];

const now = () => new Date().toISOString();
const dates = () => ({ created_at: now(), updated_at: now() });
let sequence = 0;
const files: FileAsset[] = [];
const contents = new Map<string, string>();
const documents: KnowledgeDocument[] = [];
const chunks: ChildChunk[] = [];
const datasets: Dataset[] = [];
const profiles: RetrievalProfile[] = [];

function createDataset({
  name,
  description = '',
  parser_profile = 'manual',
}: {
  name: string;
  description?: string;
  parser_profile?: string;
}): Dataset {
  const dataset: Dataset = {
    ...dates(),
    id: datasets.length ? 'local-' + ++sequence : 'sample-manuals',
    name,
    description,
    parser_profile,
    visibility: 'private',
    published_version: null,
    status: 'draft',
    is_system: false,
    retrieval_profile_id: null,
    document_count: 0,
    parent_count: 0,
    child_count: 0,
    asset_count: 0,
    failed_job_count: 0,
  };
  datasets.push(dataset);
  return dataset;
}

function find<T extends { id: string }>(items: T[], id: string): T {
  const value = items.find((item) => item.id === id);
  if (!value) throw new Error('本次演示中找不到该记录，请返回列表重新选择。');
  return value;
}

function addFile(
  name: string,
  text: string,
  size: number,
  sample = false,
): FileAsset {
  const file = {
    id: 'file-' + ++sequence,
    original_name: name,
    content_hash: '',
    mime_type: 'text/plain',
    size_bytes: size,
    storage_path: '',
    status: sample ? '示例' : '本地',
    created_at: now(),
  };
  files.push(file);
  contents.set(file.id, text);
  return file;
}

function linkDocument(
  datasetId: string,
  payload: { file_id: string; parser_profile?: string },
) {
  const dataset = find(datasets, datasetId);
  const file = find(files, payload.file_id);
  const doc: KnowledgeDocument = {
    ...dates(),
    id: 'doc-' + ++sequence,
    dataset_id: datasetId,
    file_id: file.id,
    original_name: file.original_name,
    mime_type: file.mime_type,
    parser_profile: payload.parser_profile ?? dataset.parser_profile,
    enabled: true,
    active_version: null,
    published_version: null,
    latest_job_state: null,
    latest_job_progress: 0,
  };
  documents.push(doc);
  dataset.document_count++;
  return doc;
}

function parseDocument(id: string, question = '', keywords: string[] = []) {
  const doc = find(documents, id);
  const dataset = find(datasets, doc.dataset_id);
  const version = 'v' + ++sequence;
  const text = contents.get(doc.file_id)!;
  const existing = chunks.find((item) => item.document_id === id);
  const chunk: ChildChunk = {
    id: 'chunk-' + id,
    parent_id: 'section-' + id,
    document_id: id,
    index_version: version,
    title: question || doc.original_name,
    text,
    page_start: 1,
    page_end: 1,
    token_count: Array.from(text).length,
    keywords,
    questions: question ? [question] : [],
    tags: [],
    asset_ids: [],
    enabled: true,
    edited: false,
  };
  if (existing) Object.assign(existing, chunk);
  else {
    chunks.push(chunk);
    dataset.child_count++;
    dataset.parent_count++;
  }
  Object.assign(doc, {
    active_version: version,
    latest_job_state: 'completed',
    latest_job_progress: 100,
  });
  return {
    id: 'parse-' + id,
    document_ref_id: id,
    state: 'completed',
    stage: 'completed',
    progress: 100,
    parser_version: 'local',
    index_version: version,
    error_code: null,
    error_message: null,
    started_at: now(),
    finished_at: now(),
  };
}

const sample = createDataset({
  name: '设备使用与售后服务',
  description: '音频设备、家电、网络与售后问题',
});
export const questions = samples.map((item) => item[1]);
for (const [name, question, keywords, text] of samples) {
  const file = addFile(name + '.txt', text, new Blob([text]).size, true);
  const doc = linkDocument(sample.id, { file_id: file.id });
  parseDocument(doc.id, question, keywords.split(' '));
  doc.published_version = doc.active_version;
}
sample.published_version = 'v1';
sample.status = 'published';

// Rank local text by explicit product keywords and overlapping word pairs.
export function search({
  query,
  dataset_ids,
  top_n = 5,
  min_score = 0,
}: {
  query: string;
  dataset_ids: string[];
  top_n?: number;
  min_score?: number;
}): RetrievalExplanation {
  const input = query.trim().toLowerCase();
  const pairs = Array.from(
    new Set(Array.from(input.matchAll(/(?=([\p{L}\d]{2}))/gu), (m) => m[1])),
  ).filter(
    (pair) =>
      ![
        '如何',
        '怎么',
        '可以',
        '什么',
        '处理',
        '办呢',
        '不了',
        '不能',
        '问题',
        '设备',
        '出现',
        '的吗',
      ].includes(pair),
  );
  const results: RetrievalResult[] = [];
  for (const chunk of chunks) {
    const doc = find(documents, chunk.document_id);
    if (dataset_ids.length && !dataset_ids.includes(doc.dataset_id)) continue;
    const text = (chunk.title + chunk.text).toLowerCase();
    const matches = pairs.filter((pair) => text.includes(pair)).length;
    const keyword = chunk.keywords.some(
      (key) => key && input.includes(key.toLowerCase()),
    );
    const score = Math.min(
      1,
      (keyword ? 0.65 : 0) + matches / Math.max(3, pairs.length),
    );
    if (!score || score < min_score) continue;
    results.push({
      parent_id: chunk.parent_id,
      dataset_id: doc.dataset_id,
      document_id: doc.id,
      document_version: chunk.index_version,
      title: chunk.title,
      text: chunk.text,
      product: doc.original_name,
      page_start: 1,
      page_end: 1,
      asset_ids: [],
      matched_children: [chunk.id],
      scores: { lexical: score, dense: 0, rrf: 0, rerank: 0, parent: score },
    });
  }
  const hits = results
    .sort((a, b) => b.scores.lexical - a.scores.lexical)
    .slice(0, top_n);
  return {
    query,
    mode: 'lexical-only',
    results: hits,
    rejected_reason: hits.length ? null : '没有匹配的本地资料',
    stages: {
      lexical: hits.map((hit, i) => ({
        id: hit.matched_children[0],
        title: hit.title,
        score: hit.scores.lexical,
        rank: i + 1,
      })),
    },
  };
}

const vectorMap = async (): Promise<VectorMapResponse> => ({
  status: 'no_embeddings',
  message: '当前使用本地关键词检索，向量投影需要后端模型。',
});

export const knowledge = {
  files: async () => [...files],
  datasets: async () => [...datasets],
  dataset: async (id: string) => find(datasets, id),
  createDataset: async (payload: Parameters<typeof createDataset>[0]) =>
    createDataset(payload),
  updateDataset: async (id: string, data: Record<string, unknown>) =>
    Object.assign(find(datasets, id), data),
  documents: async (id: string) =>
    documents.filter((doc) => doc.dataset_id === id),
  uploadFile: async (file: File) => {
    if (!/\.(txt|md)$/i.test(file.name) || file.size > 65536)
      throw new Error('本地演示支持 64 KB 以内的 TXT 和 Markdown 文件。');
    const text = await file.text();
    if (!text.trim()) throw new Error('文件内容为空');
    return addFile(file.name, text, file.size);
  },
  linkDocument: async (
    id: string,
    payload: { file_id: string; parser_profile?: string },
  ) => linkDocument(id, payload),
  parseDocument: async (id: string) => parseDocument(id),
  publishDataset: async (id: string, version: string) => {
    const dataset = find(datasets, id);
    dataset.published_version = version;
    dataset.status = 'published';
    for (const doc of documents.filter((d) => d.dataset_id === id))
      doc.published_version = doc.active_version;
    return { ...dataset };
  },
  chunks: async (id: string) => {
    const children = chunks.filter((c) => c.document_id === id);
    return {
      children,
      parents: children.map((c) => ({
        ...c,
        id: c.parent_id,
        heading_path: [c.title],
      })),
    };
  },
  updateChunk: async (id: string, data: Record<string, unknown>) => {
    const chunk = find(chunks, id);
    const version = 'v' + ++sequence;
    find(documents, chunk.document_id).active_version = version;
    return Object.assign(chunk, data, { edited: true, index_version: version });
  },
  retrievalProfiles: async () => [...profiles],
  createRetrievalProfile: async (data: Record<string, unknown>) => {
    const profile = {
      ...dates(),
      ...data,
      id: 'profile-' + ++sequence,
    } as RetrievalProfile;
    profiles.push(profile);
    return profile;
  },
  updateRetrievalProfile: async (id: string, data: Record<string, unknown>) =>
    Object.assign(find(profiles, id), data),
  retrievalTest: async (payload: Parameters<typeof search>[0]) =>
    search(payload),
  vectorMap,
  rebuildVectorMap: vectorMap,
  mcpSearch: async (payload: Parameters<typeof search>[0]) => {
    const result = search(payload);
    return {
      tool: 'knowledge.search',
      is_error: false,
      structured_content: result,
      content: [
        {
          type: 'text',
          text:
            result.results.map((r) => r.title + '\n' + r.text).join('\n\n') ||
            '未找到匹配资料',
        },
      ],
    };
  },
};
