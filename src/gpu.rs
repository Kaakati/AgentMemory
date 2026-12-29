//! Which graphics card is here, and embedding on it through ONNX Runtime.
//!
//! The kind of card is settled before anything is downloaded or loaded: NVIDIA runs CUDA when its libraries are there
//! and DirectML otherwise, other cards on Windows run DirectML, a Mac runs Core ML, and no card means the CPU.

use anyhow::{Result, anyhow, bail};
use ort::ep::ExecutionProviderDispatch;
use ort::session::Session;
use ort::value::Tensor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Kind {
    Nvidia,
    Amd,
    Intel,
    Apple,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Cuda,
    DirectMl,
    CoreMl,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Cuda => "CUDA",
            Backend::DirectMl => "DirectML",
            Backend::CoreMl => "Core ML",
        }
    }

    fn provider(self) -> ExecutionProviderDispatch {
        match self {
            #[cfg(any(windows, target_os = "linux"))]
            Backend::Cuda => ort::ep::CUDA::default().build().error_on_failure(),
            // Without the preference a laptop's or desktop's built-in graphics can win over the real card.
            #[cfg(windows)]
            Backend::DirectMl => ort::ep::DirectML::default()
                .with_performance_preference(ort::ep::directml::PerformancePreference::HighPerformance)
                .build()
                .error_on_failure(),
            #[cfg(target_os = "macos")]
            Backend::CoreMl => ort::ep::CoreML::default().build().error_on_failure(),
            #[allow(unreachable_patterns)]
            _ => ort::ep::CPU::default().build(),
        }
    }
}

/// The real card among the adapters the system lists, best kind first. Virtual displays and remote desktops do not count.
pub fn pick(adapters: &[String]) -> Option<(Kind, String)> {
    let kind = |name: &str| {
        let n = name.to_lowercase();
        let has = |words: &[&str]| words.iter().any(|w| n.contains(w));
        if has(&["nvidia", "geforce", "quadro", "tesla", "0x10de"]) {
            Some(Kind::Nvidia)
        } else if has(&["amd", "radeon", "0x1002"]) {
            Some(Kind::Amd)
        } else if has(&["intel", "0x8086"]) {
            Some(Kind::Intel)
        } else if has(&["apple"]) {
            Some(Kind::Apple)
        } else {
            None
        }
    };
    adapters
        .iter()
        .filter_map(|a| Some((kind(a)?, a.trim().to_owned())))
        .min_by_key(|(k, _)| *k)
}

fn adapters() -> Vec<String> {
    if cfg!(target_os = "macos") {
        return if cfg!(target_arch = "aarch64") {
            vec!["Apple GPU".into()]
        } else {
            vec![]
        };
    }
    if cfg!(windows) {
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "(Get-CimInstance Win32_VideoController).Name",
        ]);
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut cmd, 0x0800_0000);
        let out = cmd.output().map(|o| o.stdout).unwrap_or_default();
        return String::from_utf8_lossy(&out).lines().map(str::to_owned).collect();
    }
    let cards = std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten();
    cards
        .filter_map(|c| std::fs::read_to_string(c.path().join("device/vendor")).ok())
        .collect()
}

/// What this machine has. Found anew for every job that is worth a GPU, so a changed card or driver needs no setup.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub card: Option<(Kind, String)>,
    /// To be tried in this order. Empty means the CPU.
    pub backends: Vec<Backend>,
}

pub fn detect(home: &Path) -> Plan {
    let card = pick(&adapters());
    let backends = backends(
        card.as_ref().map(|c| c.0),
        cudnn_dir(home).is_some() || cfg!(target_os = "linux"),
    );
    Plan { card, backends }
}

fn backends(kind: Option<Kind>, cuda_ready: bool) -> Vec<Backend> {
    let mut out = Vec::new();
    if kind == Some(Kind::Nvidia) && cuda_ready && !cfg!(target_os = "macos") {
        out.push(Backend::Cuda);
    }
    if cfg!(windows) && kind.is_some() {
        out.push(Backend::DirectMl);
    }
    if kind == Some(Kind::Apple) {
        out.push(Backend::CoreMl);
    }
    out
}

pub struct GpuNet {
    session: Session,
    pub backend: Backend,
}

fn environment() -> Result<&'static ort::environment::Environment> {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env);
    }
    let env = ort::init().build().map_err(|e| anyhow!("ONNX Runtime: {e}"))?;
    env.set_log_level(ort::logging::LogLevel::Fatal);
    Ok(ENV.get_or_init(|| env))
}

impl GpuNet {
    /// The first backend that embeds a test input. Loading alone proves little: CUDA without cuDNN loads, then fails.
    pub fn open(model: &Path, home: &Path, backends: &[Backend]) -> Result<GpuNet> {
        #[cfg(any(windows, target_os = "linux"))]
        if backends.contains(&Backend::Cuda)
            && let Some(dir) = cudnn_dir(home)
            && let Err(e) = ort::ep::cuda::preload_dylibs(None, Some(&dir))
        {
            eprintln!("[agentmemory] cuDNN in {} did not load: {e}", dir.display());
        }
        let mut why = Vec::new();
        for &backend in backends {
            match GpuNet::with(model, backend) {
                Ok(net) => {
                    if !why.is_empty() {
                        eprintln!("[agentmemory] passed over {}", why.join("; "));
                    }
                    return Ok(net);
                }
                Err(e) => why.push(format!("{}: {}", backend.name(), first_line(&e.to_string()))),
            }
        }
        bail!(
            "{}",
            if why.is_empty() {
                "no supported graphics card".into()
            } else {
                why.join("; ")
            }
        )
    }

    fn with(model: &Path, backend: Backend) -> Result<GpuNet> {
        let open = || -> ort::Result<Session> {
            let env = environment().map_err(|e| ort::Error::new(e.to_string()))?;
            // DirectML needs memory patterns off; the others do not miss them on inputs of changing length.
            Session::builder(env)?
                .with_memory_pattern(false)?
                .with_execution_providers([backend.provider()])?
                .commit_from_file(model)
        };
        let mut net = GpuNet {
            session: open().map_err(|e| anyhow!("{e}"))?,
            backend,
        };
        net.run(&[vec![2, 1596, 1]])?;
        Ok(net)
    }

    /// Embeds right-padded token rows.
    pub fn run(&mut self, rows: &[Vec<i32>]) -> Result<Vec<Vec<f32>>> {
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let shape = [rows.len(), width];
        let cells = |f: &dyn Fn(&Vec<i32>, usize) -> i64| -> Vec<i64> {
            rows.iter().flat_map(|r| (0..width).map(move |c| f(r, c))).collect()
        };
        let ids = cells(&|r, c| r.get(c).copied().unwrap_or(0).into());
        let mask = cells(&|r, c| i64::from(c < r.len()));
        let mut run = || -> ort::Result<Vec<Vec<f32>>> {
            let out = self.session.run(ort::inputs![
                "input_ids" => Tensor::from_array((shape, ids.clone()))?,
                "attention_mask" => Tensor::from_array((shape, mask.clone()))?,
            ])?;
            let (_, data) = out["sentence_embedding"].try_extract_tensor::<f32>()?;
            Ok(data
                .chunks(data.len() / rows.len().max(1))
                .map(<[f32]>::to_vec)
                .collect())
        };
        run().map_err(|e| anyhow!("{e}"))
    }
}

fn first_line(s: &str) -> String {
    let line = s.lines().next().unwrap_or_default();
    line[..line.floor_char_boundary(160)].to_owned()
}

/// NVIDIA's cuDNN from its Python package, pinned. 400 MB, under NVIDIA's own licence.
#[cfg(windows)]
const CUDNN: Option<crate::encoder::Remote> = Some(crate::encoder::Remote {
    file: "cudnn.zip",
    url: "https://files.pythonhosted.org/packages/72/1f/be49a32a69014d8fb1d11542928deb9bb23c187c8164a3b4d091d33986a4/nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl",
    sha256: "62d58751d449331dd064c94935a8c89b39c8812b27c10b793e1c457f7a87b0c5",
});
#[cfg(not(windows))]
const CUDNN: Option<crate::encoder::Remote> = None;

fn cudnn_dir(home: &Path) -> Option<PathBuf> {
    let dir = home
        .join("cudnn/nvidia/cudnn")
        .join(if cfg!(windows) { "bin" } else { "lib" });
    dir.is_dir().then_some(dir)
}

/// Whether the CUDA 13 libraries that cuDNN sits on can be found. Fetching cuDNN without them would be 400 MB for nothing.
pub fn has_cuda() -> bool {
    let file = if cfg!(windows) {
        "cudart64_13.dll"
    } else {
        "libcudart.so.13"
    };
    let var = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
    std::env::split_paths(&std::env::var_os(var).unwrap_or_default()).any(|d| d.join(file).is_file())
}

pub fn install_cudnn(home: &Path) -> Result<()> {
    let Some(remote) = CUDNN else {
        bail!("install cuDNN 9 for CUDA 13 with your package manager on this system")
    };
    if cudnn_dir(home).is_some() {
        return Ok(());
    }
    let dir = home.join("cudnn");
    let archive = dir.join(remote.file);
    crate::encoder::ensure_files(&dir, &[remote])?;
    // Unpacked beside its place and moved in, so an interrupted run never leaves half a library behind.
    let stage = dir.join("unpacking");
    std::fs::create_dir_all(&stage)?;
    // Windows' own tar reads zip files; one from Git on the PATH does not.
    let tar = PathBuf::from(std::env::var_os("SystemRoot").unwrap_or_default()).join("System32/tar.exe");
    let done = Command::new(tar)
        .arg("-xf")
        .arg(&archive)
        .arg("-C")
        .arg(&stage)
        .status()?;
    if !done.success() {
        bail!("could not unpack {}", archive.display());
    }
    std::fs::rename(stage.join("nvidia"), dir.join("nvidia"))?;
    std::fs::remove_dir_all(&stage)?;
    std::fs::remove_file(&archive)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_real_card_wins() {
        let pick = |names: &[&str]| pick(&names.iter().map(|s| s.to_string()).collect::<Vec<_>>()).map(|c| c.0);
        let here = [
            "Meta Virtual Monitor",
            "Intel(R) Graphics",
            "NVIDIA GeForce RTX 5070 Ti",
        ];
        assert_eq!(pick(&here), Some(Kind::Nvidia));
        assert_eq!(
            pick(&["Intel(R) UHD Graphics", "AMD Radeon RX 7800 XT"]),
            Some(Kind::Amd)
        );
        assert_eq!(pick(&["0x8086\n"]), Some(Kind::Intel));
        assert_eq!(pick(&["Microsoft Basic Display Adapter", ""]), None);
        assert!(backends(None, true).is_empty());
        assert!(!backends(Some(Kind::Nvidia), false).contains(&Backend::Cuda));
    }
}
