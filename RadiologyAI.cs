using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;

namespace RadiologyAI
{
    static class Program
    {
        private const int Port = 8501;
        private const string AppUrl = "http://localhost:8501";

        [STAThread]
        static void Main()
        {
            try
            {
                string baseDir = AppDomain.CurrentDomain.BaseDirectory;
                string venvPython = Path.Combine(baseDir, "venv", "Scripts", "python.exe");
                string guiScript = Path.Combine(baseDir, "bone_web_gui.py");

                if (!File.Exists(venvPython) || !File.Exists(guiScript))
                {
                    MessageBox.Show(
                        "Could not locate the virtual environment or bone_web_gui.py.\nPlease run RadiologyAI.exe from the application directory (D:\\bone).",
                        "Radiology AI - Initialization Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return;
                }

                // Check if server is already running on Port 8501
                if (!IsPortOpen(Port))
                {
                    // Start Streamlit headless background service (hidden window)
                    ProcessStartInfo psi = new ProcessStartInfo
                    {
                        FileName = venvPython,
                        Arguments = string.Format("-m streamlit run \"{0}\" --server.port {1} --server.headless true", guiScript, Port),
                        WorkingDirectory = baseDir,
                        CreateNoWindow = true,
                        UseShellExecute = false,
                        WindowStyle = ProcessWindowStyle.Hidden
                    };

                    Process.Start(psi);

                    // Wait for server to become responsive (up to 20 seconds)
                    int attempts = 0;
                    while (!IsPortOpen(Port) && attempts < 40)
                    {
                        Thread.Sleep(500);
                        attempts++;
                    }
                }

                // Launch browser to the live workstation
                Process.Start(new ProcessStartInfo
                {
                    FileName = AppUrl,
                    UseShellExecute = true
                });
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "Error launching Radiology AI CAD Workstation:\n" + ex.Message,
                    "Radiology AI CAD Workstation",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
            }
        }

        private static bool IsPortOpen(int port)
        {
            try
            {
                using (TcpClient client = new TcpClient())
                {
                    var result = client.BeginConnect("127.0.0.1", port, null, null);
                    bool success = result.AsyncWaitHandle.WaitOne(300);
                    if (success)
                    {
                        client.EndConnect(result);
                        return true;
                    }
                    return false;
                }
            }
            catch
            {
                return false;
            }
        }
    }
}
