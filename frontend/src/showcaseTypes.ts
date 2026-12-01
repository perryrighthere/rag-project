export type Scenario = {
  id: string;
  title: string;
  title_en: string;
  query: string;
  filters: Record<string, unknown>;
  orchestrator: string;
  learning_goal: string;
};
export type Demo = {
  enabled: boolean;
  session_id?: string;
  phase: string;
  indexed?: number;
  total?: number;
  cleanup_attempts?: Record<string, number>;
  cleanup?: Record<string, string>;
  errors?: string[];
  collections: {
    id: string;
    kb_id: string;
    title: string;
    title_en: string;
    description: string;
    description_en: string;
    document_count: number;
    questions: Scenario[];
  }[];
};
export type Chunk = {
  chunk_id: string;
  chunk_index: number;
  text: string;
  heading_path: string;
  page_start?: number;
  page_end?: number;
  source_uri?: string;
  metadata: Record<string, unknown>;
  embedding_model?: string;
  embedding_dim?: number;
};
