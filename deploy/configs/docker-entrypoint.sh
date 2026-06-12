#!/bin/sh
# Extract nameserver from /etc/resolv.conf for nginx resolver directive.
# Docker uses 127.0.0.11, podman uses the network gateway — this works for both.
export NAMESERVER=$(awk '/^nameserver/{print $2; exit}' /etc/resolv.conf)
envsubst '$NAMESERVER' < /etc/nginx/nginx.conf.template > /tmp/nginx.conf
exec nginx -c /tmp/nginx.conf -g 'daemon off;'
