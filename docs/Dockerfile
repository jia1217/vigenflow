# The docs website as a small image, for reading it offline or on your own network:
#   docker run --rm -p 8080:8080 ghcr.io/jia1217/vigenflow-docs
# then open http://localhost:8080/. To build it from the repository root:
#   docker build -f docs/Dockerfile -t vigenflow-docs .

FROM node:22-alpine AS site
RUN apk add --no-cache python3
WORKDIR /src
COPY README.md ./
COPY assets assets
COPY docs docs
WORKDIR /src/docs
RUN npm ci && npm run build

# Only the web server (one program, MIT or Apache-2.0) and the site.
FROM joseluisq/static-web-server:2.44.4
LABEL org.opencontainers.image.source="https://github.com/jia1217/vigenflow" \
      org.opencontainers.image.title="VigenFlow docs" \
      org.opencontainers.image.description="The VigenFlow docs website in English and Chinese. Run it with -p 8080:8080 and open http://localhost:8080/" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=site /src/docs/.vitepress/dist /site
ENV SERVER_ROOT=/site SERVER_PORT=8080 SERVER_ERROR_PAGE_404=/site/404.html
EXPOSE 8080
USER 65534:65534
