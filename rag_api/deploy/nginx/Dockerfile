# Nginx config image ke andar "bake" karo: jo version test hua, bilkul wahi deploy hoga
# (host ki kisi file par depend nahi karta, isliye Jenkins/kisi bhi server se deploy ho sakta hai)
FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
