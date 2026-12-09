"""
Deploy OpenShift cluster using kcli.
Supports both local and remote libvirt hosts.
Default topology is SNO (Single Node OpenShift): 1 control plane, 0 workers.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from common import DeployError, run
from config import DEFAULT_MIN_FREE_SPACE_GB, get_cluster_topology_description
from kcli_preflight import ensure_kcli_installed, ensure_pull_secret_exists, ensure_kcli_config
from shared.oc_runner import OcRunner, LocalOcRunner, RemoteOcRunner, REMOTE_KUBECONFIG
from vm import attach_pci_devices, destroy_vm


# MachineConfig that wipes the pre-baked RHCOS container storage on first boot,
# before crio starts. This is the composefs/overlay workaround applied
# declaratively via ignition (through kcli's manifests/ injection) instead of by
# shutting the VMs down mid-install and running guestfish — which is what forced
# killing kcli and skipping its bootstrap teardown. See deploy_remote().
_COMPOSEFS_MANIFEST_NAME = "99-master-wipe-prebaked-container-storage.yaml"
_COMPOSEFS_MANIFEST = """\
apiVersion: machineconfiguration.openshift.io/v1
kind: MachineConfig
metadata:
  labels:
    machineconfiguration.openshift.io/role: master
  name: 99-master-wipe-prebaked-container-storage
spec:
  config:
    ignition:
      version: 3.2.0
    systemd:
      units:
      - name: wipe-prebaked-container-storage.service
        enabled: true
        contents: |
          [Unit]
          Description=Wipe incompatible pre-baked RHCOS container storage (composefs workaround)
          DefaultDependencies=no
          After=local-fs.target
          Before=crio.service kubelet.service
          ConditionPathExists=/var/lib/containers/storage
          [Service]
          Type=oneshot
          RemainAfterExit=yes
          ExecStart=/usr/bin/bash -c 'rm -rf /var/lib/containers/storage/*'
          [Install]
          WantedBy=multi-user.target
"""


def _write_composefs_workaround_manifest(manifests_dir: Path) -> None:
    """Write the composefs-workaround MachineConfig into a kcli manifests/ dir.

    kcli copies ``manifests/*.yaml`` from its working directory into the install
    manifests before deployment, so the control-plane ignition carries the
    storage-wipe unit from the very first boot.
    """
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / _COMPOSEFS_MANIFEST_NAME).write_text(_COMPOSEFS_MANIFEST)


def push_ssh_key_to_remote(host: str, user: str) -> None:
    """Copy the CI runner's SSH private key to the remote host.

    kcli injects the CI runner's public key into VMs, but the remote host
    needs the matching private key to SSH into its own VMs.
    """
    from shared.ssh import ssh_key_path, scp_cmd, ssh_cmd

    local_key = Path(ssh_key_path) if ssh_key_path else Path.home() / ".ssh" / "id_rsa"
    if not local_key.exists():
        print("  No SSH key to push — skipping.")
        return

    print("Copying SSH key to remote host for VM access")
    scp_cmd(str(local_key), f"{user}@{host}:/root/.ssh/id_rsa")
    ssh_cmd(host, user, "chmod 600 /root/.ssh/id_rsa", check=False)
    ssh_cmd(
        host, user,
        "ssh-keygen -y -f /root/.ssh/id_rsa > /root/.ssh/id_rsa.pub 2>/dev/null",
        check=False,
    )


def build_kcli_params(params: Dict[str, str]) -> List[str]:
    """
    Build kcli -P parameter arguments from params dict.
    
    Returns:
        List of ["-P", "key=value", "-P", "key2=value2", ...]
    """
    args = []
    for key, value in params.items():
        args.extend(["-P", f"{key}={value}"])
    return args


def deploy_cluster(
    params: Dict[str, Any],
    remote_host: Optional[str],
    remote_user: str,
    wait_timeout: int,
    ssh_key: Optional[str],
    pci_devices: Optional[List[str]],
    libvirt_pool_path: Optional[str] = None,
    min_free_space_gb: float = DEFAULT_MIN_FREE_SPACE_GB,
) -> str:
    """
    Main deployment flow, driven by the kcli parameters.

    Deploys the cluster and waits for it to be ready. Does NOT install
    operators or run tests — use the separate 'operators' and 'test-gpu'
    commands for those.

    Args:
        params: Parameters dictionary (from config.get_kcli_params)
        remote_host: Remote libvirt host (None for local deployment)
        remote_user: SSH user for remote host
        wait_timeout: Timeout in seconds for cluster ready (remote only)
        ssh_key: Path to SSH private key file (optional)
        pci_devices: List of PCI device addresses for passthrough (e.g., ["0000:b3:00.0"])
        libvirt_pool_path: Optional explicit override for the libvirt default storage
            pool directory. Leave unset to auto-select the mount with the most free space.
        min_free_space_gb: Minimum free space (GB) required for a storage location

    Returns:
        The actual deployed OCP version string (e.g. "4.22.1").
    """
    ensure_kcli_installed()
    
    cluster_name = params["cluster"]
    api_ip = params["api_ip"]
    domain = params["domain"]
    ctlplanes = int(params["ctlplanes"])
    workers = int(params["workers"])

    # Remove existing kcli cluster artifacts directory, if present
    clusters_dir = Path.home() / ".kcli" / "clusters" / cluster_name
    if clusters_dir.is_dir():
        print(f"Removing existing kcli cluster artifacts directory: {clusters_dir}")
        shutil.rmtree(clusters_dir)

    pull_secret_path_str = params.get("pull_secret", "")
    if not pull_secret_path_str:
        raise DeployError("Missing 'pull_secret' in parameters.")
    pull_secret_path = Path(pull_secret_path_str)

    ensure_pull_secret_exists(pull_secret_path)

    # Handle remote vs local deployment
    if remote_host:
        return deploy_remote(
            params=params,
            cluster_name=cluster_name,
            api_ip=api_ip,
            domain=domain,
            ctlplanes=ctlplanes,
            workers=workers,
            remote_host=remote_host,
            remote_user=remote_user,
            wait_timeout=wait_timeout,
            ssh_key=ssh_key,
            pci_devices=pci_devices,
            libvirt_pool_path=libvirt_pool_path,
            min_free_space_gb=min_free_space_gb,
        )
    else:
        return deploy_local(
            params=params,
            ctlplanes=ctlplanes,
            workers=workers,
        )


def get_deployed_cluster_version(oc: OcRunner) -> str:
    """Query the actual OCP version running on the cluster.

    Works with both LocalOcRunner and RemoteOcRunner.
    Returns the version string (e.g. "4.22.1") or empty string on failure.
    """
    result = oc.oc("get", "clusterversion", "version", "--no-headers", timeout=30)
    if result.returncode != 0 or not result.stdout:
        print(f"  Warning: failed to query cluster version (rc={result.returncode})")
        return ""
    # Output format: NAME VERSION AVAILABLE PROGRESSING SINCE STATUS
    parts = result.stdout.strip().split()
    if len(parts) >= 2:
        return parts[1]
    return ""


def deploy_local(
    params: Dict[str, Any],
    ctlplanes: int,
    workers: int,
) -> str:
    """Deploy OpenShift cluster locally using kcli.

    Returns the actual deployed OCP version (e.g. "4.22.1").
    """
    ensure_kcli_config()

    topology = get_cluster_topology_description(ctlplanes, workers)

    # Build kcli command with all parameters via -P flags
    kcli_cmd = ["kcli", "create", "cluster", "openshift"]
    kcli_cmd.extend(build_kcli_params(params))
    
    print(f"\nStarting OpenShift deployment [{topology}] with kcli...")
    print(f"  kcli command: {' '.join(kcli_cmd)}")
    run(kcli_cmd, check=True)

    cluster_name = params["cluster"]
    kubeconfig = Path.home() / ".kcli" / "clusters" / cluster_name / "auth" / "kubeconfig"
    oc = LocalOcRunner(str(kubeconfig))
    actual_version = get_deployed_cluster_version(oc)
    print(f"\nOpenShift deployment [{topology}] command has completed. (version: {actual_version})")
    return actual_version


def _destroy_stale_bootstraps(
    remote_host: str,
    remote_user: str,
    cluster_name: str,
) -> None:
    """Destroy any bootstrap VMs from other clusters on the host.

    All clusters share the same API VIP via keepalived. A stale bootstrap
    from a previous deployment will compete for the VIP and prevent the
    new cluster's control plane from fetching its ignition config.
    """
    from shared.ssh import ssh_cmd

    r = ssh_cmd(remote_host, remote_user, "virsh list --all --name", check=False)
    if r.returncode != 0 or not r.stdout:
        return

    current_bootstrap = f"{cluster_name}-bootstrap"
    for line in r.stdout.strip().splitlines():
        vm = line.strip()
        if vm and vm.endswith("-bootstrap") and vm != current_bootstrap:
            print(f"  Destroying stale bootstrap VM: {vm}")
            destroy_vm(remote_host, remote_user, vm)


def deploy_remote(
    params: Dict[str, Any],
    cluster_name: str,
    api_ip: str,
    domain: str,
    ctlplanes: int,
    workers: int,
    remote_host: str,
    remote_user: str,
    wait_timeout: int,
    ssh_key: Optional[str] = None,
    pci_devices: Optional[List[str]] = None,
    libvirt_pool_path: Optional[str] = None,
    min_free_space_gb: float = DEFAULT_MIN_FREE_SPACE_GB,
) -> str:
    """Deploy OpenShift cluster on a remote libvirt host.

    Returns the actual deployed OCP version (e.g. "4.22.1").
    """
    from remote import (
        setup_remote_libvirt,
        ensure_host_pci_passthrough,
        configure_kcli_remote_client,
        setup_remote_cluster_access,
        wait_for_cluster_ready,
        verify_bootstrap_teardown,
        get_cluster_status,
        print_access_instructions,
        set_ssh_key_path,
    )

    topology = get_cluster_topology_description(ctlplanes, workers)
    
    if ssh_key:
        set_ssh_key_path(ssh_key)
        print(f"Using SSH key: {ssh_key}")
    
    print(f"\n{'='*60}")
    print(f"Remote OpenShift Deployment [{topology}]")
    print(f"{'='*60}")
    print(f"Remote Host: {remote_user}@{remote_host}")
    print(f"Cluster Name: {cluster_name}")
    print(f"Topology: {topology}")
    print(f"API IP: {api_ip}")
    print(f"Domain: {domain}")
    print(f"Wait Timeout: {wait_timeout}s")
    if ssh_key:
        print(f"SSH Key: {ssh_key}")
    print(f"{'='*60}\n")

    # Step 1: Setup remote host (idempotent)
    print("Step 1: Setting up remote host...")
    setup_remote_libvirt(
        remote_host, remote_user,
        libvirt_pool_path=libvirt_pool_path,
        min_free_space_gb=min_free_space_gb,
    )

    # Step 1b: Ensure PCI passthrough is enabled on the host (may reboot)
    if pci_devices:
        print("\nStep 1b: Ensuring PCI passthrough is enabled on host...")
        ensure_host_pci_passthrough(remote_host, remote_user, pci_devices)

    # Step 2: Configure kcli client
    print("\nStep 2: Configuring kcli client...")
    kcli_client = configure_kcli_remote_client(remote_host, remote_user)

    # Step 3: Clean up any existing cluster
    print(f"\nStep 3: Cleaning up any existing cluster '{cluster_name}'...")
    _destroy_stale_bootstraps(remote_host, remote_user, cluster_name)
    run(["kcli", "-C", kcli_client, "delete", "cluster", cluster_name, "--yes"], check=False)
    clusters_dir = Path.home() / ".kcli" / "clusters" / cluster_name
    if clusters_dir.is_dir():
        shutil.rmtree(clusters_dir)
    
    # Step 4: Deploy the cluster and let kcli run to completion.
    #
    # kcli (openshift-install) handles the full lifecycle, including the
    # bootstrap-complete handoff and teardown: it destroys the bootstrap VM,
    # removes the bootstrap etcd member, and writes the kube-system/bootstrap
    # marker. Skipping that teardown (by killing kcli early) deadlocks the
    # install — openshift-apiserver stays at APIServicesAvailable:
    # PreconditionNotReady and the stale bootstrap etcd member breaks quorum.
    #
    # The composefs/overlay container-storage bug is handled declaratively via a
    # first-boot MachineConfig injected through kcli's manifests/ directory (see
    # _write_composefs_workaround_manifest), so we no longer need to interrupt
    # the install to run guestfish. PCI GPU attachment is deferred to after the
    # install, since the GPU is not needed to bring the cluster up.
    print(f"\nStep 4: Deploying OpenShift cluster [{topology}]...")

    workdir = Path(tempfile.mkdtemp(prefix=f"kcli-{cluster_name}-"))
    _write_composefs_workaround_manifest(workdir / "manifests")

    kcli_cmd = ["kcli", "-C", kcli_client, "create", "cluster", "openshift"]
    kcli_cmd.extend(build_kcli_params(params))

    print(f"  kcli command: {' '.join(kcli_cmd)}")
    print(f"  Working dir (composefs manifest injected): {workdir}")
    print("  Running kcli to completion (this includes bootstrap teardown)...")

    try:
        result = subprocess.run(kcli_cmd, cwd=str(workdir))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if result.returncode != 0:
        raise DeployError(
            f"kcli cluster deployment failed with exit code {result.returncode}"
        )

    print("\nVMs on remote host:")
    run(["kcli", "-C", kcli_client, "list", "vm"], check=False)

    # Step 5: Setup remote cluster access
    print("\nStep 5: Setting up remote cluster access...")
    push_ssh_key_to_remote(remote_host, remote_user)
    setup_remote_cluster_access(remote_host, remote_user, cluster_name, api_ip, domain)

    # Step 6: Verify the cluster is ready.
    # kcli already waited for install-complete; this is a sanity check and gives
    # consistent status output across both deploy paths.
    print("\nStep 6: Verifying cluster is ready...")
    wait_for_cluster_ready(remote_host, remote_user, api_ip, wait_timeout)

    # Assert kcli actually completed the bootstrap teardown. If it did not,
    # fail now with a clear message instead of leaving a silently-wedged
    # cluster (missing bootstrap marker / stale bootstrap VM).
    verify_bootstrap_teardown(remote_host, remote_user, cluster_name)

    # Step 7: Attach PCI GPU device(s) after the install, then wait for the
    # control plane to rejoin following the attach reboot.
    if pci_devices:
        print("\nStep 7: Attaching PCI device(s) to control plane VM (post-install)...")
        ctlplane_vm = f"{cluster_name}-ctlplane-0"
        attach_pci_devices(remote_host, remote_user, ctlplane_vm, pci_devices)
        print("  Waiting for control plane to rejoin after PCI attach reboot...")
        wait_for_cluster_ready(remote_host, remote_user, api_ip, wait_timeout)

    # Final status
    print("\n" + "=" * 60)
    print("CLUSTER STATUS")
    print("=" * 60)
    status = get_cluster_status(remote_host, remote_user)
    print(status)
    
    print_access_instructions(
        host=remote_host,
        user=remote_user,
        cluster_name=cluster_name,
        api_ip=api_ip,
        domain=domain,
        kcli_client=kcli_client,
    )

    oc = RemoteOcRunner(remote_host, remote_user, REMOTE_KUBECONFIG)
    actual_version = get_deployed_cluster_version(oc)
    print(f"\nDeployment completed successfully! (version: {actual_version})")
    return actual_version
