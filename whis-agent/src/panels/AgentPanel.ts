import * as vscode from "vscode";
import * as fs from "fs";
import * as path from "path";
import { WhisClient } from "../api/whisClient";

export class AgentPanel {
  public static currentPanel: AgentPanel | undefined;
  public static readonly viewType = "whis.agentPanel";

  private readonly _panel: vscode.WebviewPanel;
  private readonly _extensionUri: vscode.Uri;
  private readonly _client: WhisClient;
  private _disposables: vscode.Disposable[] = [];
  private _pollTimer?: NodeJS.Timeout;
  private _activeTaskId?: string;

  public static createOrShow(extensionUri: vscode.Uri, client: WhisClient) {
    const column = vscode.window.activeTextEditor
      ? vscode.window.activeTextEditor.viewColumn
      : undefined;

    if (AgentPanel.currentPanel) {
      AgentPanel.currentPanel._panel.reveal(column);
      return;
    }

    const panel = vscode.window.createWebviewPanel(
      AgentPanel.viewType,
      "WHIS Agent",
      column || vscode.ViewColumn.Two,
      {
        enableScripts: true,
        localResourceRoots: [vscode.Uri.joinPath(extensionUri, "media")],
        retainContextWhenHidden: true,
      }
    );

    AgentPanel.currentPanel = new AgentPanel(panel, extensionUri, client);
  }

  private constructor(panel: vscode.WebviewPanel, extensionUri: vscode.Uri, client: WhisClient) {
    this._panel = panel;
    this._extensionUri = extensionUri;
    this._client = client;

    this._update();

    this._panel.onDidDispose(() => this.dispose(), null, this._disposables);

    this._panel.webview.onDidReceiveMessage(
      async (message) => {
        switch (message.command) {
          case "checkHealth":
            try {
              const h = await this._client.getHealth();
              this._postMessage({ type: "healthStatus", ok: true, data: h });
            } catch (err: any) {
              this._postMessage({ type: "healthStatus", ok: false, error: err.message });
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
              this._postMessage({ type: "taskCreated", taskId: res.task_id, state: res.state });
              this._startPolling(res.task_id);
            } catch (err: any) {
              vscode.window.showErrorMessage(`WHIS Submit Failed: ${err.message}`);
              this._postMessage({ type: "error", message: err.message });
            }
            break;

          case "getTask":
            try {
              this._activeTaskId = message.taskId;
              const task = await this._client.getTask(message.taskId);
              this._postMessage({ type: "taskUpdate", task });
              if (!["Completed", "Failed", "Cancelled"].includes(task.state)) {
                this._startPolling(message.taskId);
              }
            } catch (err: any) {
              this._postMessage({ type: "error", message: err.message });
            }
            break;

          case "listTasks":
            try {
              const tasks = await this._client.listTasks();
              this._postMessage({ type: "taskList", tasks });
            } catch (err: any) {
              this._postMessage({ type: "error", message: err.message });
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
              // Graceful failure
            }
            break;

          case "transcribe":
            try {
              const tr = await this._client.transcribe();
              this._postMessage({ type: "transcriptResult", transcript: tr.transcript });
            } catch (err: any) {
              this._postMessage({ type: "transcriptResult", error: err.message });
            }
            break;
          case "getModels":
            try {
              const catalog = await this._client.getModels();
              this._postMessage({ type: "modelList", ...catalog });
            } catch (err: any) {
              this._postMessage({ type: "modelList", models: [], error: err.message });
            }
            break;
        }
      },
      null,
      this._disposables
    );
  }

  private _startPolling(taskId: string): void {
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
    }
    this._pollTimer = setInterval(async () => {
      try {
        const task = await this._client.getTask(taskId);
        this._postMessage({ type: "taskUpdate", task });
        if (["Completed", "Failed", "Cancelled"].includes(task.state)) {
          clearInterval(this._pollTimer!);
          this._pollTimer = undefined;
        }
      } catch (e) {
        // Ignore polling error
      }
    }, 2000);
  }

  private _postMessage(msg: any): void {
    this._panel.webview.postMessage(msg);
  }

  public dispose() {
    AgentPanel.currentPanel = undefined;
    if (this._pollTimer) {
      clearInterval(this._pollTimer);
    }
    this._panel.dispose();
    while (this._disposables.length) {
      const x = this._disposables.pop();
      if (x) {
        x.dispose();
      }
    }
  }

  private _update() {
    const htmlPath = path.join(this._extensionUri.fsPath, "media", "panel.html");
    if (fs.existsSync(htmlPath)) {
      this._panel.webview.html = fs.readFileSync(htmlPath, "utf8");
    } else {
      this._panel.webview.html = `<!DOCTYPE html><html><body><h1>WHIS Agent Panel</h1><p>media/panel.html not found</p></body></html>`;
    }
  }
}
