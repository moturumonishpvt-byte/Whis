import * as http from "http";
import * as url from "url";

export interface TaskSummary {
  task_id: string;
  objective: string;
  state: string;
  created_at: number;
}

export interface TaskDetail extends TaskSummary {
  workspace: string;
  plan_json?: string;
  plan?: any;
  checkpoint_ref?: string;
  updated_at: number;
  error?: string;
  report_json?: string;
  report?: any;
  events?: any[];
}

export class WhisClient {
  private baseUrl: string;

  constructor(baseUrl: string = "http://127.0.0.1:7878") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  setBaseUrl(baseUrl: string): void {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  private request<T>(method: string, path: string, body?: any): Promise<T> {
    return new Promise((resolve, reject) => {
      const parsedUrl = url.parse(`${this.baseUrl}${path}`);
      const postData = body ? JSON.stringify(body) : "";

      const options: http.RequestOptions = {
        hostname: parsedUrl.hostname,
        port: parsedUrl.port || 7878,
        path: parsedUrl.path,
        method: method,
        headers: {
          "Content-Type": "application/json",
          ...(body ? { "Content-Length": Buffer.byteLength(postData) } : {}),
        },
        timeout: 10000,
      };

      const req = http.request(options, (res) => {
        let raw = "";
        res.on("data", (chunk) => (raw += chunk));
        res.on("end", () => {
          try {
            const data = JSON.parse(raw);
            if (res.statusCode && res.statusCode >= 400) {
              reject(new Error(data.error || `HTTP ${res.statusCode}`));
            } else {
              resolve(data as T);
            }
          } catch (err) {
            if (res.statusCode && res.statusCode >= 400) {
              reject(new Error(`HTTP ${res.statusCode}: ${raw}`));
            } else {
              resolve(raw as unknown as T);
            }
          }
        });
      });

      req.on("error", (err) => reject(err));
      req.on("timeout", () => {
        req.destroy();
        reject(new Error("Request timed out"));
      });

      if (postData) {
        req.write(postData);
      }
      req.end();
    });
  }

  async getHealth(): Promise<{ status: string; version: string; resources?: any }> {
    return this.request<{ status: string; version: string; resources?: any }>("GET", "/api/health");
  }

  async submitTask(
    objective: string,
    workspace?: string,
    mode: "auto" | "manual" = "auto",
    modelId?: string,
  ): Promise<{ task_id: string; state: string }> {
    return this.request<{ task_id: string; state: string }>("POST", "/api/tasks", {
      objective,
      workspace,
      mode,
      ...(modelId ? { model_id: modelId } : {}),
    });
  }

  async getTask(taskId: string): Promise<TaskDetail> {
    return this.request<TaskDetail>("GET", `/api/tasks/${taskId}`);
  }

  async listTasks(): Promise<TaskSummary[]> {
    return this.request<TaskSummary[]>("GET", "/api/tasks");
  }

  async approveTask(taskId: string): Promise<{ ok: boolean; action: string }> {
    return this.request<{ ok: boolean; action: string }>("POST", `/api/tasks/${taskId}/approve`);
  }

  async cancelTask(taskId: string): Promise<{ ok: boolean; action: string }> {
    return this.request<{ ok: boolean; action: string }>("POST", `/api/tasks/${taskId}/cancel`);
  }

  async pauseTask(taskId: string): Promise<{ ok: boolean; action: string }> {
    return this.request<{ ok: boolean; action: string }>("POST", `/api/tasks/${taskId}/pause`);
  }

  async resumeTask(taskId: string): Promise<{ ok: boolean; action: string }> {
    return this.request<{ ok: boolean; action: string }>("POST", `/api/tasks/${taskId}/resume`);
  }

  async speak(text: string): Promise<{ ok: boolean }> {
    return this.request<{ ok: boolean }>("POST", "/api/voice/speak", { text });
  }

  async transcribe(): Promise<{ transcript: string; error?: string }> {
    return this.request<{ transcript: string; error?: string }>("POST", "/api/voice/transcribe");
  }

  async getModels(): Promise<{ models: any[]; mode: string }> {
    return this.request<{ models: any[]; mode: string }>("GET", "/api/models");
  }

  async chat(payload: { prompt: string; mode: "auto" | "manual"; model_id?: string }): Promise<any> {
    return this.request<any>("POST", "/api/chat", payload);
  }
}
