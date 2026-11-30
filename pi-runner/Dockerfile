FROM docker:29.0.4-cli AS docker-cli
FROM node:22.23.2-bookworm-slim
COPY --from=docker-cli /usr/local/bin/docker /usr/local/bin/docker
WORKDIR /runner
COPY pi-runner/package*.json ./
RUN npm ci
COPY pi-runner/tsconfig.json ./
COPY pi-runner/src ./src
RUN npm run build
CMD ["node", "dist/server.js"]
