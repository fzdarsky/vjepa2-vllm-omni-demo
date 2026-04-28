# RHEL 10 GPU Bootc Image

Build a custom RHEL 10 AMI with pre-installed NVIDIA drivers using bootc-image-builder.

## Why?

Runtime NVIDIA driver installation on EC2 is problematic:
- Slow (~15 min for DKMS compilation)
- Kernel mismatches after stop/start require rebuilds
- Network timeouts cause deployment failures

This approach bakes NVIDIA drivers into the AMI at build time.

## Prerequisites

1. **Red Hat registry access** - `registry.redhat.io` requires RHEL subscription
   ```bash
   podman login registry.redhat.io
   ```

2. **S3 bucket** - Create bucket for AMI upload
   ```bash
   aws s3 mb s3://vllm-jepa-bootc-images --region us-east-2
   ```

3. **IAM vmimport role** - Required for EC2 AMI import (see below)

## Quick Start

```bash
cd deploy/bootc

# Build and push bootc container
podman build -f Containerfile.rhel10 -t quay.io/fzdarsky/rhel10-nv-bootc:latest .
podman push quay.io/fzdarsky/rhel10-nv-bootc:latest

# Build AMI (requires S3 bucket and vmimport role)
./build-ami.sh
```

## AWS vmimport Role Setup

```bash
# Create trust policy
cat > trust-policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "vmie.amazonaws.com"},
    "Action": "sts:AssumeRole",
    "Condition": {"StringEquals": {"sts:Externalid": "vmimport"}}
  }]
}
EOF

aws iam create-role --role-name vmimport \
  --assume-role-policy-document file://trust-policy.json

# Attach policy (update bucket name if different)
cat > role-policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:GetBucketLocation", "s3:GetObject", "s3:ListBucket"],
    "Resource": ["arn:aws:s3:::vllm-jepa-bootc-images", "arn:aws:s3:::vllm-jepa-bootc-images/*"]
  }, {
    "Effect": "Allow",
    "Action": ["ec2:ModifySnapshotAttribute", "ec2:CopySnapshot", "ec2:RegisterImage", "ec2:Describe*"],
    "Resource": "*"
  }]
}
EOF

aws iam put-role-policy --role-name vmimport \
  --policy-name vmimport \
  --policy-document file://role-policy.json
```

## Using the Custom AMI

Once the AMI is built, use it with the deploy script:

```bash
cd ../aws-ec2
AMI_ID=ami-0123456789abcdef0 ./deploy.sh launch
```

The instance will boot with NVIDIA drivers ready - no runtime installation needed.

## Files

| File | Purpose |
|------|---------|
| `Containerfile.rhel10` | Bootc container with NVIDIA drivers |
| `nvidia-cdi-generate.service` | Systemd service to generate CDI spec on boot |
| `config.toml` | bootc-image-builder customizations |
| `build-ami.sh` | Build script for container and AMI |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `IMAGE_NAME` | `rhel10-nv-bootc` | Container/AMI name |
| `AWS_BUCKET` | `vllm-jepa-bootc-images` | S3 bucket for AMI upload |
| `AWS_REGION` | `us-east-2` | Target AWS region |
| `REGISTRY` | `quay.io/fzdarsky` | Container registry |

## Notes

- **Secure Boot**: Pre-compiled nvidia-open modules from Red Hat repos are signed
- **Kernel updates**: The driver is tied to the kernel in the bootc image
- **Build time**: Container build ~10 min; AMI conversion ~15 min

## Key Implementation Details

### ext4 Filesystem (not XFS)

The AMI uses `--rootfs ext4` instead of the default XFS. XFS images suffer from LSN (Log Sequence Number) corruption during the AMI import process.

### Pre-compiled NVIDIA Drivers (nvidia-open)

RHEL 10 provides `nvidia-open` meta-package with pre-compiled, signed kernel modules. No DKMS compilation needed:

```dockerfile
RUN dnf -y \
    --enablerepo=rhel-10-for-x86_64-extensions-rpms \
    --enablerepo=rhel-10-for-x86_64-supplementary-rpms \
    install nvidia-open nvidia-container-toolkit
```

### ec2-user Configuration

bootc images default to `cloud-user`. To use the standard AWS `ec2-user`:

```dockerfile
RUN useradd -m -G wheel ec2-user && \
    echo "ec2-user ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/ec2-user
RUN echo -e "system_info:\n  default_user:\n    name: ec2-user" > /etc/cloud/cloud.cfg.d/99-ec2-user.cfg
```
