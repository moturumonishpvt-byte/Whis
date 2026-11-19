import * as vscode from "vscode";
import * as child_process from "child_process";
import * as path from "path";
import { WhisClient } from "./api/whisClient";
import { AgentPanel } from "./panels/AgentPanel";
import { AgentViewProvider } from "./panels/AgentViewProvider";

let serverProcess: child_process.ChildProcess | undefined;
let statusBarItem: vscode.StatusBarItem;
let whisClient: WhisClient;

export function activate(context: vscode.ExtensionContext) {
  const config = vscode.workspace.getConfiguration("whis");
  const serverUrl = config.get<string>("serverUrl", "http://127.0.0.1:7878");
  const autoStart = config.get<boolean>("autoStartServer", true);

  whisClient = new WhisClient(serverUrl);

  // Register Sidebar WebviewViewProvider for "whis-panel"
  const sidebarProvider = new AgentViewProvider(context.extensionUri, whisClient);
  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(AgentViewProvider.viewType, sidebarProvider, {
      webviewOptions: { retainContextWhenHidden: true },
    })
  );

  // Status Bar
  statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Right, 100);
  statusBarItem.command = "whis.openPanel";
  statusBarItem.text = "$(gear) WHIS";
  statusBarItem.tooltip = "WHIS Autonomous Agent";
  statusBarItem.show();
  context.subscriptions.push(statusBarItem);

  // Commands
  context.subscriptions.push(
    vscode.commands.registerCommand("whis.openPanel", () => {
      vscode.commands.executeCommand("whis-panel.focus");
      AgentPanel.createOrShow(context.extensionUri, whisClient);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("whis.startServer", () => {
      startBackendServer(context);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("whis.stopServer", () => {
      stopBackendServer();
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand("whis.submitTask", async () => {
      const objective = await vscode.window.showInputBox({
        prompt: "Describe the engineering objective for WHIS",
        placeHolder: "e.g., Fix the failing test in auth_test.py",
      });
      if (objective) {
        try {
          const workspace = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
          const res = await whisClient.submitTask(objective, workspace);
          vscode.window.showInformationMessage(`WHIS Task started: ${res.task_id} (${res.state})`);
          vscode.commands.executeCommand("whis-panel.focus");
          sidebarProvider.postMessage({ type: "taskCreated", taskId: res.task_id, state: res.state });
          sidebarProvider.startPolling(res.task_id);
          AgentPanel.createOrShow(context.extensionUri, whisClient);
        } catch (err: any) {
          vscode.window.showErrorMessage(`WHIS Submit Failed: ${err.message}`);
        }
      }
    })
  );

  // Update status bar periodically
  checkServerHealth();
  const interval = setInterval(checkServerHealth, 10000);
  context.subscriptions.push({ dispose: () => clearInterval(interval) });

  // Auto-start backend server if configured
  if (autoStart) {
    whisClient
      .getHealth()
      .then(() => {
        updateStatus(true);
      })
      .catch(() => {
        startBackendServer(context);
      });
  }
}

async function checkServerHealth() {
  try {
    await whisClient.getHealth();
    updateStatus(true);
  } catch {
    updateStatus(false);
  }
}

function updateStatus(online: boolean) {
  if (online) {
    statusBarItem.text = "$(circle-filled) WHIS";
    statusBarItem.color = "#3fb950";
    statusBarItem.tooltip = "WHIS Server: Online";
  } else {
    statusBarItem.text = "$(circle-outline) WHIS";
    statusBarItem.color = "#f85149";
    statusBarItem.tooltip = "WHIS Server: Offline (click to open panel)";
  }
}

function startBackendServer(context: vscode.ExtensionContext) {
  if (serverProcess) {
    vscode.window.showInformationMessage("WHIS server is already running.");
    return;
  }

  const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || process.cwd();
  const pythonPath =
    vscode.workspace.getConfiguration("whis").get<string>("pythonPath") ||
    path.join(workspaceRoot, ".venv", "Scripts", "python.exe");

  try {
    serverProcess = child_process.spawn(pythonPath, ["-m", "app.api.server"], {
      cwd: workspaceRoot,
      env: { ...process.env },
      stdio: "ignore",
    });

    serverProcess.on("exit", () => {
      serverProcess = undefined;
      updateStatus(false);
    });

    vscode.window.showInformationMessage("Starting WHIS backend server...");
    setTimeout(checkServerHealth, 2000);
  } catch (err: any) {
    vscode.window.showErrorMessage(`Failed to start WHIS server: ${err.message}`);
  }
}

function stopBackendServer() {
  if (serverProcess) {
    serverProcess.kill();
    serverProcess = undefined;
    updateStatus(false);
    vscode.window.showInformationMessage("WHIS server stopped.");
  }
}

export function deactivate() {
  stopBackendServer();
}
