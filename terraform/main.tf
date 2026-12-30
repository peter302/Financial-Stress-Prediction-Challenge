terraform {
  required_providers {
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = ">= 2.30, < 3.0"
    }
  }
}

provider "kubernetes" {
  config_path    = "~/.kube/config"
  config_context = "kind-fs"
}

variable "replicas" {
  type    = number
  default = 2
}

variable "image" {
  type    = string
  default = "mbaikuria/financial-stress:v1"
}

resource "kubernetes_deployment_v1" "api" {
  metadata {
    name = "fs-api"
  }
  spec {
    replicas = var.replicas
    selector {
      match_labels = {
        app = "fs-api"
      }
    }
    template {
      metadata {
        labels = {
          app = "fs-api"
        }
      }
      spec {
        container {
          name              = "api"
          image             = var.image
          image_pull_policy = "IfNotPresent"
          port {
            container_port = 8000
          }
          readiness_probe {
            http_get {
              path = "/health"
              port = 8000
            }
            initial_delay_seconds = 10
          }
          resources {
            limits = {
              memory = "1Gi"
            }
          }
        }
      }
    }
  }
}

resource "kubernetes_service_v1" "api" {
  metadata {
    name = "fs-api"
  }
  spec {
    selector = {
      app = "fs-api"
    }
    port {
      port        = 80
      target_port = 8000
    }
  }
}
