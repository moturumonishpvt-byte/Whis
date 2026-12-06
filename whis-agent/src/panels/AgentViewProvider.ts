import * as vscode from "vscode";
import * as fs from "fs";
import * as path from "path";
import { WhisClient } from "../api/whisClient";

export class AgentViewProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = "whis-panel";
  private _view?: vscode.WebviewView;
  private _pollTimer?: NodeJS.Timeout;
  private _activeTaskId?: string;
  private _disposables: vscode.Disposable[] = [];

  constructor(
    private readonly _extensionUri: vscode.Uri,
    private readonly _client: WhisClient
  ) {}

  public resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken
  ): void {
    this._view = webviewView;

    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this._extensionUri, "media")],
    };

    webviewView.webview.html = this._getHtmlForWebview();

    this._sendInitContext();

    webviewView.onDidChangeVisibility(
      () => {
        if (webviewView.visible) {
          this._sendInitContext();
        }
      },
      null,
      this._disposables
    );

    webviewView.onDidDispose(
      () => {
        this.dispose();
      },
      null,
      this._disposables
    );

    webviewView.webview.onDidReceiveMessage(
      async (message) => {
        await this.handleMessage(message);
      },
      null,
      this._disposables
    );
  }

  public async handleMessage(message: any): Promise<void> {
    switch (message.command) {
      case "checkHealth":
        try {
          const h = await this._client.getHealth();
          this.postMessage({ type: "healthStatus", ok: true, data: h });
        } catch (err: any) {
          this.postMessage({ type: "healthStatus", ok: false, error: err.message });
        }
        break;

      case "submitTask":
        try {
          const workspace = message.workspace || vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
          const res = await this._client.submitTask(
            message.objective,
            workspace,
            message.mode,
            message.modelId,
          );
          this._activeTaskId = res.task_id;
          this.postMessage({ type: "taskCreated", taskId: res.task_id, state: res.state });
          this.startPolling(res.task_id);
        } catch (err: any) {
          vscode.window.showErrorMessage(`WHIS Submit Failed: ${err.message}`);
          this.postMessage({ type: "error", message: err.message });
        }
        break;

      case "getTask":
        try {
          this._activeTaskId = message.taskId;
          const task = await this._client.getTask(message.taskId);
          this.postMessage({ type: "taskUpdate", task });
          if (!["Completed", "Failed", "Cancelled"].includes(task.state)) {
            this.startPolling(message.taskId);
          }
        } catch (err: any) {
          this.postMessage({ type: "error", message: err.message });
        }
        break;

      case "listTasks":
        try {
          const tasks = await this._client.listTasks();
          this.postMessage({ type: "taskList", tasks });
        } catch (err: any) {
          this.postMessage({ type: "error", message: err.message });
        }
        break;

      case "approveTask":
        try {
          await this._client.approveTask(message.taskId);
          vscode.window.showInformationMessage("WHIS: Task approved.");
        } catch (err: any) {
          vscode.window.showErrorMessage(`WHIS Approve Failed: ${err.message}`);
        }
        break;

      case "cancelTask":
        try {
          await this._client.cancelTask(message.taskId);
          vscode.window.showInformationMessage("WHIS: Task cancelled.");
        } catch (err: any) {
          vscode.window.showErrorMessage(`WHIS Cancel Failed: ${err.message}`);
        }
        break;

      case "pauseTask":
        try {
          await this._client.pauseTask(message.taskId);
        } catch (err: any) {
          vscode.window.showErrorMessage(`WHIS Pause Failed: ${err.message}`);
        }
        break;

      case "resumeTask":
        try {
          await this._client.resumeTask(message.taskId);
        } catch (err: any) {
          vscode.window.showErrorMessage(`WHIS Resume Failed: ${err.message}`);
        }
        break;

      case "speak":
        try {
          await this._client.speak(message.text);
        } catch (err: any) {
          // Graceful fallback
        }
        break;

      case "transcribe":
        try {
          const tr = await this._client.transcribe();
          this.postMessage({ type: "transcriptResult", transcript: tr.transcript });
        } catch (err: any) {
          this.postMessage({ type: "transcriptResult", error: err.message });
        }
        break;
      case "getModels":
        try {
          const catalog = await this._client.getModels();
          this.postMessage({ type: "modelList", ...catalog });
        } catch (err: any) {
          this.postMessage({ type: "modelList", models: [], error: err.message });
        }
        break;
    }
  }

  public postMessage(msg: any): void {
    if (this._view) {
      this._view.webview.postMessage(msg);
    }
  }

  public _sendInitContext(): void {
    const ws = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
    this.postMessage({ type: "initContext", workspace: ws, activeTaskId: this._activeTaskId });
    this._client.getHealth().then(
      (h) => this.postMessage({ type: "healthStatus", ok: true, data: h }),
      (err) => this.postMessage({ type: "healthStatus", ok: false, error: err.message })
    );
    if (this._activeTaskId) {
      this._client
        .getTask(this._activeTaskId)
        .then((task) => {
          this.postMessage({ type: "taskUpdate", task });
        })
        .catch(() => {});
    }
  }

  public startPolling(taskId: string): void {
    this._activeTaskId = taskId;
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
    }
    this._pollTimer = setInterval(async () => {
      try {
        const task = await this._client.getTask(taskId);
        this.postMessage({ type: "taskUpdate", task });
        if (["Completed", "Failed", "Cancelled"].includes(task.state)) {
          clearInterval(this._pollTimer!);
          this._pollTimer = undefined;
        }
      } catch (e) {
        // Ignore polling error
      }
    }, 1500);
  }

  private _getHtmlForWebview(): string {
    const htmlPath = path.join(this._extensionUri.fsPath, "media", "panel.html");
    if (fs.existsSync(htmlPath)) {
      return fs.readFileSync(htmlPath, "utf8");
    }
    return `<!DOCTYPE html><html><body><h1>WHIS Agent</h1><p>media/panel.html not found</p></body></html>`;
  }

  public dispose(): void {
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
      this._pollTimer = undefined;
    }
    while (this._disposables.length) {
      const d = this._disposables.pop();
      if (d) {
        d.dispose();
      }
    }
  }
}
