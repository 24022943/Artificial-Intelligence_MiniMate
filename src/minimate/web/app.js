'use strict';
const $=id=>document.getElementById(id);
const intents=['greeting','focus_session_control','check_focus_session','schedule_reminder','repeat_response','open_question','out_of_scope'];
const metrics=[['asr_ms','ASR'],['classifier_ms','CLASSIFIER'],['dispatch_ms','DISPATCH'],['persistence_ms','PERSISTENCE'],['tts_ms','TTS']];
let snapshot=null,online=false,page=0,historyVersion=0,currentId=null,clockOffset=0,socket=null,historyTimer=null,recordingStartedAt=null;
const limit=20;
const number=value=>value==null?'—':Number(value).toLocaleString('vi-VN',{maximumFractionDigits:1});
const localDate=value=>value?new Date(value).toLocaleString('vi-VN',{day:'2-digit',month:'2-digit',year:'numeric',hour:'2-digit',minute:'2-digit'}):'—';
function setText(id,value){$(id).textContent=value??'—';}
function notice(message){$('notice').hidden=!message;$('notice').textContent=message||'';}
function formatElapsed(ms){
  const total=Math.min(60,Math.max(0,Math.floor(ms/1000)));
  return `${String(Math.floor(total/60)).padStart(2,'0')}:${String(total%60).padStart(2,'0')}`;
}
async function api(url,options={}){
  const response=await fetch(url,options);
  if(!response.ok){let message;try{const data=await response.json();message=typeof data.detail==='string'?data.detail:JSON.stringify(data.detail);}catch{message=`Lỗi kết nối (${response.status})`;}throw new Error(message);}
  return response.json();
}
function renderRecordTimer(){
  const isRecording=!!snapshot?.recording;
  const isProcessing=online&&snapshot?.ready&&!!snapshot?.busy&&!isRecording;
  const pillText=isRecording?formatElapsed(Date.now()-(recordingStartedAt||Date.now())):(isProcessing?'…':'Space');
  setText('recordTimer',pillText);
  setText('floatingRecordTimer',pillText);
  if(isRecording){
    const elapsedSec=Math.min(60,Math.max(0,Math.floor((Date.now()-(recordingStartedAt||Date.now()))/1000)));
    const remaining=Math.max(0,60-elapsedSec);
    setText('recordMeta',remaining<=10?`Sắp đạt giới hạn 60s (còn ${remaining}s) · Bấm để dừng`:'Đang nghe từ micro · Bấm hoặc nhấn Space để dừng');
  }
}
function controls(){
  const isRecording=!!snapshot?.recording;
  const isProcessing=online&&snapshot?.ready&&!!snapshot?.busy&&!isRecording;
  const enabled=online&&snapshot?.ready&&!snapshot?.busy;
  if(isRecording&&!recordingStartedAt)recordingStartedAt=Date.now();
  else if(!isRecording)recordingStartedAt=null;

  for(const btn of [$('recordButton'),$('floatingRecordButton')]){
    btn.disabled=!enabled;
    btn.classList.toggle('recording',isRecording);
    btn.classList.toggle('processing',isProcessing);
    btn.setAttribute('aria-pressed',String(isRecording));
  }
  if(isRecording){
    setText('recordLabel','Dừng ghi âm');
    setText('floatingRecordLabel','Dừng ghi âm');
  }else if(isProcessing){
    setText('recordLabel','Đang xử lý…');
    setText('recordMeta','Đang nhận dạng giọng nói và tạo phản hồi');
    setText('floatingRecordLabel','Đang xử lý…');
  }else if(!online){
    setText('recordLabel','Đang kết nối…');
    setText('recordMeta','Chờ kết nối lại với server cục bộ');
    setText('floatingRecordLabel','Đang kết nối…');
  }else if(!snapshot?.ready){
    setText('recordLabel','Đang nạp model…');
    setText('recordMeta','Vui lòng đợi vài giây để sẵn sàng');
    setText('floatingRecordLabel','Đang nạp…');
  }else{
    setText('recordLabel','Bấm để nói');
    setText('recordMeta','Bấm nút hoặc nhấn Space · tối đa 60s');
    setText('floatingRecordLabel','Bấm để nói');
  }
  renderRecordTimer();

  const inputEnabled=enabled&&!isRecording;
  $('sendButton').disabled=!inputEnabled;
  $('textInput').disabled=!inputEnabled;
  $('wavInput').disabled=!inputEnabled;
  document.querySelector('.file-button').classList.toggle('disabled',!inputEnabled);
  $('ttsToggle').disabled=!online;
}
let lastNotifications='';
function renderNotifications(events=[]){
  const key=JSON.stringify(events);if(key===lastNotifications)return;lastNotifications=key;
  const list=$('notifications');list.replaceChildren();setText('alarmCount',Math.min(10,events.length));
  if(!events.length){const li=document.createElement('li');li.className='empty';li.textContent='Chưa có thông báo.';list.append(li);}
  const labels={pending:'Đến hạn · đang chờ đọc',delivered:'Đã thông báo',failed:'Lỗi phát loa',missed:'Đã lỡ khi ứng dụng ngừng/chậm',interrupted:'Gián đoạn · cần kiểm tra',cancelled:'Đã hủy',suppressed:'Đã hết khi ứng dụng chưa chạy · không đọc loa'};
  for(const event of events.slice(0,10)){const li=document.createElement('li');li.textContent=event.content;const time=document.createElement('time');time.textContent=localDate(event.scheduled_at)+' · '+(labels[event.status]||event.status)+(event.audio_status==='muted'?' · tắt tiếng':'');li.append(time);if(event.error){const error=document.createElement('small');error.className='error-text';error.textContent=event.error;li.append(error);}list.append(li);}
}
function renderSnapshot(data){
  snapshot=data;clockOffset=Date.parse(data.server_time)-Date.now();
  const state=data.device_state||'idle';setText('deviceState',state);
  $('stateLamp').className='lamp '+state;
  $('ttsToggle').checked=data.tts_enabled;
  for(const [key,prefix] of [['classifier','classifier'],['asr','asr'],['tts','tts']]){
    const engine=data.engines[key];setText(prefix+'Name',engine.name);
    setText(prefix+'Status',key==='tts'&&!data.tts_enabled?'Tắt tiếng':({ready:'Sẵn sàng',loading:'Đang nạp…',on_demand:'Nạp khi sử dụng'}[engine.status]||engine.status));
  }
  notice(data.error?(typeof data.error==='string'?data.error:JSON.stringify(data.error)):(!data.ready?'Đang nạp engine nhận diện intent. Bạn có thể xem nhật ký trong lúc chờ.':''));
  const ul=$('reminders');ul.replaceChildren();
  setText('reminderCount',data.reminders.length);
  if(!data.reminders.length){const li=document.createElement('li');li.className='empty';li.textContent='Chưa có lời nhắc sắp tới.';ul.append(li);}
  for(const reminder of data.reminders){const li=document.createElement('li');const content=document.createElement('span');content.textContent=reminder.content+(reminder.repeat_label?' · '+reminder.repeat_label:'');const time=document.createElement('time');time.textContent=localDate(reminder.reminder_at);li.append(content,time);ul.append(li);}
  if(data.last_result&&data.last_result.request_id!==currentId)renderResult(data.last_result);
  renderNotifications(data.notifications||[]);renderCountdown();controls();
}
function renderCountdown(){
  const s=snapshot?.session;if(!s)return;
  setText('sessionState',s.state);
  let remaining=0;
  if(s.state==='active'&&s.ends_at)remaining=Math.max(0,Math.ceil((Date.parse(s.ends_at)-(Date.now()+clockOffset))/1000));
  else if(s.state==='paused')remaining=Math.max(0,Math.ceil(s.remaining_seconds||0));
  const minutes=Math.floor(remaining/60),seconds=remaining%60;
  setText('countdown',['active','paused','completed'].includes(s.state)?`${String(minutes).padStart(2,'0')}:${String(seconds).padStart(2,'0')}`:'--:--');
  const hints={idle:'Chưa có phiên học đang chạy.',awaiting_duration:'Đang chờ bạn cho biết thời lượng.',active:remaining?'Đang tập trung. Mỗi phút đều có giá trị.':'Đã hết giờ · chờ xác nhận completed từ server.',paused:'Đã tạm dừng · thời gian còn lại được giữ nguyên.',completed:'Đã hoàn thành phiên học. Nghỉ một chút nhé.',cancelled:'Phiên học đã được hủy.'};
  setText('sessionHint',hints[s.state]||s.state);
  const duration=(s.duration_minutes||0)*60;
  $('sessionProgress').style.width=(s.state==='completed'?100:['active','paused'].includes(s.state)&&duration?100*(1-remaining/duration):0)+'%';
}
function renderPrediction(r){
  setText('predictedIntent',r.predicted_intent);setText('confidence',r.confidence==null?'—':(r.confidence*100).toFixed(2)+'%');
  const subEl=$('predictedSubAction');if(subEl){const sub=r.sub_action||'';subEl.textContent=sub;subEl.hidden=!sub;}
  $('confidenceBar').style.width=Math.max(0,Math.min(100,(r.confidence||0)*100))+'%';
  const slotsBox=$('predictedSlots');
  if(slotsBox){
    const slots=Array.isArray(r.slots)?r.slots:[];
    slotsBox.replaceChildren();
    slotsBox.hidden=!slots.length;
    for(const s of slots){const chip=document.createElement('span');chip.className='slot-chip';const lbl=document.createElement('b');lbl.textContent=s.label;chip.append(lbl,document.createTextNode(' '+s.text));slotsBox.append(chip);}
  }
  setText('effectiveIntent',r.intent);setText('route',r.route);setText('routingReason',r.routing_reason);setText('action',r.action);
}
function renderLatency(r={}){
  const maximum=Math.max(1,...metrics.map(([key])=>r[key]||0));const container=$('latencyBars');container.replaceChildren();
  for(const [key,label] of metrics){const item=document.createElement('div');item.className='latency-item';const title=document.createElement('small');title.textContent=label;const value=document.createElement('strong');value.textContent=number(r[key])+' ms';const track=document.createElement('div');track.className='bar-track';const bar=document.createElement('div');bar.style.width=(r[key]==null?0:Math.max(r[key]>0?2:0,100*r[key]/maximum))+'%';track.append(bar);item.append(title,value,track);container.append(item);}
  setText('totalLatency',`Tổng ${number(r.total_ms)} ms`);
}
function renderResult(result){
  currentId=result.request_id;const record=result.telemetry||{};setText('requestId',result.request_id.slice(0,12));$('requestId').title=result.request_id;
  setText('inputText',result.text||'(Chưa nhận được văn bản)');$('inputText').classList.remove('placeholder');
  const response=result.response||{};
  setText('inputSource',result.source);renderPrediction({...record,slots:response.slots||record.slots,sub_action:response.sub_action||record.sub_action});
  setText('responseText',response.text||'Chưa có phản hồi.');$('responseText').classList.remove('placeholder');
  const error=result.error;const errors=[error?.message,...(result.telemetry_errors||[]).map(e=>`Nhật ký ${e.sink}: ${e.message}`)].filter(Boolean);
  $('requestError').hidden=!errors.length;setText('requestError',errors.join(' · '));renderLatency(record);scheduleHistory();
}
function filters(){const params=new URLSearchParams();for(const [id,key] of [['intentFilter','intent'],['sourceFilter','source'],['errorFilter','status']])if($(id).value)params.set(key,$(id).value);return params;}
function scheduleHistory(){clearTimeout(historyTimer);historyTimer=setTimeout(loadHistory,120);}
async function loadHistory(){
  const version=++historyVersion,params=filters();$('exportCsv').href='/api/export.csv?'+params;
  params.set('limit',limit);params.set('offset',page*limit);
  try{const data=await api('/api/history?'+params);if(version!==historyVersion)return;
    if(page>0&&page*limit>=data.total){page=Math.max(0,Math.ceil(data.total/limit)-1);return loadHistory();}
    const tbody=$('historyBody');tbody.replaceChildren();
    if(!data.records.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=5;td.className='empty';td.textContent='Không có yêu cầu phù hợp với bộ lọc.';tr.append(td);tbody.append(tr);}
    for(const record of data.records){const tr=document.createElement('tr');tr.className='history-row';tr.tabIndex=0;tr.setAttribute('aria-label',`Xem JSON yêu cầu ${record.request_id}`);
      const time=document.createElement('td');time.textContent=localDate(record.created_at);const source=document.createElement('small');source.textContent=record.source;time.append(source);
      const input=document.createElement('td');input.textContent=record.input_text||'(Không có văn bản)';
      const route=document.createElement('td'),intent=document.createElement('code');intent.textContent=record.intent||'—';const routeText=document.createElement('small');routeText.textContent=record.route||record.error_stage||'—';route.append(intent,routeText);
      const total=document.createElement('td');total.textContent=number(record.total_ms)+' ms';
      const status=document.createElement('td'),pill=document.createElement('span');pill.className=record.status==='error'?'error-pill':'ok-pill';pill.textContent=record.status==='error'?'Có lỗi':'Thành công';status.append(pill);
      tr.append(time,input,route,total,status);const open=()=>{let detail={...record};try{detail.response=JSON.parse(detail.response_json);delete detail.response_json;}catch{}setText('jsonDetail',JSON.stringify(detail,null,2));$('jsonDialog').showModal();};tr.addEventListener('click',open);tr.addEventListener('keydown',e=>{if(e.key==='Enter'){e.preventDefault();open();}});tbody.append(tr);
    }
    const stats=data.stats;setText('historyCount',`${data.total} yêu cầu`);setText('statCount',stats.requests);setText('statMean',number(stats.metrics.total_ms.mean)+' ms');setText('statP95',number(stats.metrics.total_ms.p95)+' ms');setText('statErrors',stats.requests?(100*stats.errors/stats.requests).toFixed(1)+'%':'0%');
    setText('pageLabel',`Trang ${page+1} / ${Math.max(1,Math.ceil(data.total/limit))}`);$('previousPage').disabled=page===0;$('nextPage').disabled=(page+1)*limit>=data.total;
  }catch(error){notice('Không tải được nhật ký: '+error.message);}
}
function connect(){
  socket=new WebSocket(`${location.protocol==='https:'?'wss':'ws'}://${location.host}/ws`);
  socket.onopen=()=>{online=true;setText('connection','● Đã kết nối');$('connection').className='connection online';controls();loadHistory();};
  socket.onmessage=event=>{const message=JSON.parse(event.data);if(message.type==='snapshot')renderSnapshot(message.data);else if(message.type==='result')renderResult(message.data);else if(message.type==='input'){setText('requestId',message.data.request_id.slice(0,12));setText('inputText',message.data.text||'(Chưa nhận được văn bản)');setText('inputSource',message.data.source);$('inputText').classList.remove('placeholder');renderPrediction({});renderLatency();setText('responseText','Đang xử lý yêu cầu…');}else if(message.type==='progress'){setText('requestId',message.data.request_id.slice(0,12));renderPrediction(message.data);if(message.data.text)setText('responseText',message.data.text);}else if(message.type==='alarm'){if(snapshot){snapshot.notifications=[message.data,...(snapshot.notifications||[]).filter(e=>e.id!==message.data.id)];renderNotifications(snapshot.notifications);}}else if(message.type==='notice')notice(message.data.error);};
  socket.onclose=()=>{online=false;setText('connection','○ Mất kết nối · đang thử lại');$('connection').className='connection';controls();setTimeout(connect,1500);};
  socket.onerror=()=>socket.close();
}
async function command(path,body){
  if(snapshot){snapshot.busy=true;controls();}
  try{return await api(path,{method:'POST',headers:body?{'Content-Type':'application/json'}:{},body:body?JSON.stringify(body):undefined});}
  catch(error){notice(error.message);try{renderSnapshot(await api('/api/snapshot'));}catch{}return null;}
}
function toggleRecording(){
  if($('recordButton').disabled)return;
  command(snapshot?.recording?'/api/record/stop':'/api/record/start');
}
for(const intent of intents){const option=document.createElement('option');option.value=intent;option.textContent=intent;$('intentFilter').append(option);}
$('textForm').addEventListener('submit',async event=>{event.preventDefault();const text=$('textInput').value.trim();if(!text){notice('Vui lòng nhập nội dung.');return;}setText('inputText',text);setText('inputSource','text');setText('responseText','Đang xử lý yêu cầu…');$('inputText').classList.remove('placeholder');renderPrediction({});renderLatency();await command('/api/text',{text});});
$('textInput').addEventListener('keydown',event=>{if((event.ctrlKey||event.metaKey)&&event.key==='Enter'){event.preventDefault();$('textForm').requestSubmit();}});
$('recordButton').addEventListener('click',toggleRecording);
$('floatingRecordButton').addEventListener('click',toggleRecording);
document.addEventListener('keydown',event=>{
  if(event.code!=='Space'||event.repeat||event.ctrlKey||event.altKey||event.metaKey)return;
  if($('jsonDialog').open)return;
  const active=document.activeElement;
  if(active&&(active.isContentEditable||['INPUT','TEXTAREA','SELECT','BUTTON','A'].includes(active.tagName)))return;
  if($('recordButton').disabled)return;
  event.preventDefault();
  toggleRecording();
});
$('wavInput').addEventListener('change',async event=>{const file=event.target.files[0];if(!file)return;if(file.size>20*1024*1024){notice('File WAV tối đa 20 MB.');event.target.value='';return;}const body=new FormData();body.append('file',file);if(snapshot){snapshot.busy=true;controls();}setText('inputText','Đang nhận dạng: '+file.name);setText('inputSource','wav');try{await api('/api/wav',{method:'POST',body});}catch(error){notice(error.message);try{renderSnapshot(await api('/api/snapshot'));}catch{}}event.target.value='';});
$('ttsToggle').addEventListener('change',async event=>{try{await api('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({tts_enabled:event.target.checked})});}catch(error){notice(error.message);event.target.checked=!event.target.checked;}});
for(const id of ['intentFilter','sourceFilter','errorFilter'])$(id).addEventListener('change',()=>{page=0;loadHistory();});
$('previousPage').addEventListener('click',()=>{page=Math.max(0,page-1);loadHistory();});$('nextPage').addEventListener('click',()=>{page++;loadHistory();});
$('closeDialog').addEventListener('click',()=>$('jsonDialog').close());
renderLatency();connect();setInterval(()=>{renderCountdown();renderRecordTimer();},250);setInterval(()=>{if(online)loadHistory();},5000);
