# Security policy

The current release is the supported line for fixes. Report issues involving authentication, room access, backup or key handling, or inadvertent disclosure through GitHub's private vulnerability reporting when the repository enables it. Include the version, affected component, impact, and steps to reproduce using synthetic data.

The default server listens on loopback. For shared rooms across devices, use trusted HTTPS, require separate accounts, and set the external origin explicitly. Use strong passwords before exposing the service to a network. The [deployment guide](docs/INSTALL.md#other-devices) describes the configuration. Audio and voiceprints are sensitive data. Keep the data directory and all backups private.
