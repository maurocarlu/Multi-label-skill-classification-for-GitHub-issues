# Prometheus + Alertmanager Alerting Report

This report documents the configuration and verification of the alerting system for the Hopcroft Project.

## 1. Alerting Rules
The `monitoring/prometheus/alert_rules.yml` file is configured with the following rules:
- **ServiceDown**: Triggers if a service is unreachable for 1 minute.
- **HighErrorRate**: Triggers if the error rate exceeds 10%.
- **SlowRequests**: Triggers if the 95th percentile of request latency exceeds 2 seconds.

## 2. Alertmanager Configuration
The `monitoring/alertmanager/config.yml` file includes:
- **Grouping**: Alerts are grouped by `alertname` and `severity`.
- **Inhibition**: Critical alerts suppress warning-level alerts.
- **Receiver**: A webhook receiver is configured to forward notifications.

## 3. Verification of "Firing" Alert
The test was conducted by stopping the `hopcroft-api` container and waiting for the 1-minute threshold to be reached.

### Verification Proofs:

1. **Prometheus - Alert Firing**:
The following image shows the `ServiceDown` alert in the **FIRING** state within the Prometheus dashboard.
![Prometheus Firing Alert](prometheus_firing.png)

2. **Alertmanager - Notification Received**:
The following image shows the Alertmanager interface with the alert correctly received from Prometheus.
![Alertmanager Firing Alert](alertmanager_firing.png)

### Restoration
Following verification, the `hopcroft-api` service was restarted and monitored until it returned to a healthy state.
