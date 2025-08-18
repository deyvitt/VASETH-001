{{- define "vaseth.name" -}}
{{- default .Chart.Name .Values.nameOverride -}}
{{- end -}}

{{- define "vaseth.fullname" -}}
{{- printf "%s-%s" (include "vaseth.name" .) .Release.Name -}}
{{- end -}}
